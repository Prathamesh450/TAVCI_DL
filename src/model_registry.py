"""Model catalogue, role assignment and lazy construction of a :class:`Toolbox`.

Two local system modes, one common interface (:class:`~src.vision_models.VisionLanguageModel`):

=========  ==================================================================================
baseline   BLIP caption only - the original project, no verification model
local      open-weight VLM(s) on your machine (+ optional detector / OCR / CLIP); no image leaves the machine
=========  ==================================================================================

Nothing is downloaded or contacted when a toolbox is built: adapters load weights on first use. Every choice is
driven by environment variables or a JSON file (``EAIC_MODELS_CONFIG``), never by hardcoded keys.
Catalogue entries marked ``verified=False`` were written from general knowledge and have NOT been checked against the
hub/provider from this sandbox; see ``docs/MODEL_SELECTION.md`` for what was and was not verified.
"""
from __future__ import annotations

import json
import os
import re
import importlib.util
import hashlib
import math
from functools import lru_cache
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from config import CLIP_MODEL
from .gpu_memory import (MemoryMonitor, MemoryPolicy, ResidencyManager, default_backend,
                         estimate_streaming_load_peak_ram_gb, gb, process_ram_bytes, system_ram_bytes)
from .grounding import Florence2Grounder, Grounder, HFZeroShotGrounder, VLMGrounder
from .toolbox import Toolbox, family_of
from .usage import UsageTracker
from .vision_models import (BlipVLM, HFLocalVLM, OpenAICompatibleVLM, Pricing, VisionLanguageModel,
                            is_local_url)
from .llama_cpp_backend import (GGUF_PROFILES, LlamaCppServer, LlamaCppVLM,
                                _listener_process_info, _manifest_file_record,
                                local_resource_snapshot, local_cpu_resource_snapshot, resolve_llama_server_executable,
                                shared_server)
from .llama_runtime_attestation import LLAMA_CPP_BUILD_ID
from .local_analyse_resource_policy import (DEFAULT_MINIMUM_RAM_GIB, POLICY_ID as LOCAL_STANDARD_ANALYSE_POLICY_ID,
    load_policy as load_local_standard_analyse_policy, minimum_ram_for_model)
from .verification import VerificationConfiguration, validate_model_pair

MODES = ("baseline", "local")
ROLES = ("generator", "verifier", "light", "grounder", "ocr", "clip")


@lru_cache(maxsize=32)
def _cached_file_sha256(path: str, size: int, mtime_ns: int, ctime_ns: int) -> str:
    """Hash a locally installed artifact once per observed file identity."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _gguf_asset_readiness(path: Path) -> Dict[str, Any]:
    """Validate one GGUF against its recorded trusted digest without downloading."""
    if not path.is_file():
        return {"ready": False, "status": "Missing", "reason": f"file is missing: {path}", "path": str(path)}
    try:
        with path.open("rb") as stream:
            if stream.read(4) != b"GGUF":
                return {"ready": False, "status": "Invalid model/projector", "reason": f"invalid GGUF header: {path}", "path": str(path)}
        stat = path.stat()
        actual = _cached_file_sha256(str(path.resolve()), int(stat.st_size), int(stat.st_mtime_ns),
                                     int(getattr(stat, "st_ctime_ns", 0)))
        record = _manifest_file_record(path)
        expected = str(record.get("recorded_sha256") or "").lower()
        if (record.get("integrity_verified") is not True or record.get("trusted_digest_matched") is not True
                or not re.fullmatch(r"[0-9a-f]{64}", expected)):
            return {"ready": False, "status": "Unknown identity", "reason": f"trusted manifest digest is unavailable for {path.name}",
                    "path": str(path), "actual_sha256": actual, "manifest": record.get("manifest")}
        if actual != expected:
            return {"ready": False, "status": "Invalid model/projector", "reason": f"SHA-256 differs from the trusted local manifest for {path.name}",
                    "path": str(path), "expected_sha256": expected, "actual_sha256": actual,
                    "manifest": record.get("manifest")}
        return {"ready": True, "status": "Verified", "reason": "GGUF header and trusted SHA-256 match",
                "path": str(path.resolve()), "sha256": actual, "manifest": record.get("manifest")}
    except Exception as exc:
        return {"ready": False, "status": "Unknown identity", "reason": f"could not validate {path.name}: {type(exc).__name__}: {exc}",
                "path": str(path)}


def _runtime_status_from_error(message: str) -> str:
    text = message.casefold()
    if "no loopback listener" in text or "health check failed" in text or "server is not running" in text:
        return "Server unavailable"
    if "alias" in text or "command line" in text or "identity" in text or "listener" in text or "executable" in text:
        return "Server identity mismatch"
    if "sidecar" in text or "attestation" in text:
        return "Attestation missing or invalid"
    if "model/projector" in text or "gguf" in text:
        return "Invalid model/projector"
    if "cuda" in text or "offload" in text or "projector" in text:
        return "CUDA attestation incomplete"
    return "Unknown"


def _inspect_qwen3b_runtime(profile: Any, executable: Path, model_path: Path,
                            projector_path: Path) -> Dict[str, Any]:
    """Read-only check using the same strict CUDA gate as the experiment runner."""
    if profile.key != "qwen2.5-vl-3b":
        return {"ready": False, "status": "Unknown", "reason": "strict runtime attestation is currently defined only for the Qwen2.5-VL-3B profile"}
    listener = _listener_process_info(8091)
    pid = listener.get("pid")
    if not listener.get("listening") or not pid:
        return {"ready": False, "status": "Server unavailable", "reason": "no verified 127.0.0.1 listener was found on port 8091", "listener": listener}
    server = LlamaCppServer(executable, model_path, projector_path, port=8091,
                            context_size=profile.context_size, gpu_layers=profile.gpu_layers,
                            mmproj_offload=profile.mmproj_offload, parallel=profile.parallel,
                            alias=profile.alias)
    adapter = LlamaCppVLM(server, profile.original_model_id, family=profile.family)
    adapter.attach_existing_server = True
    sidecar = None
    try:
        available, why = adapter.available()
        if not available:
            return {"ready": False, "status": _runtime_status_from_error(why), "reason": why, "listener": listener}
        sidecar_value = os.environ.get("EAIC_LLAMA_SERVER_ATTESTATION")
        log_dir = Path(__file__).resolve().parents[1] / "results" / "llama_logs"
        if sidecar_value:
            sidecar = Path(sidecar_value).expanduser().resolve()
        else:
            matches = []
            for candidate in log_dir.glob("llama-qwen3b-*.runtime.json"):
                try:
                    if int(json.loads(candidate.read_text(encoding="utf-8-sig")).get("server_pid", -1)) == int(pid):
                        matches.append(candidate.resolve())
                except Exception:
                    continue
            if len(matches) != 1:
                status = "Attestation missing or invalid" if not matches else "Unknown"
                return {"ready": False, "status": status,
                        "reason": (f"no launcher runtime sidecar matches live listener PID {pid}" if not matches else
                                   f"multiple launcher sidecars match live listener PID {pid}; identity is ambiguous"),
                        "listener": listener, "endpoint_healthy": True,
                        "sidecar_candidates": [str(path) for path in matches]}
            sidecar = matches[0]
        from scripts.run_tavci_conditions import _validate_cuda_server_runtime
        local_policy = load_local_standard_analyse_policy()
        root = model_path.parent.resolve()
        config = {"require_cuda": True, "port": 8091, "context_size": profile.context_size,
                  "gpu_layers": profile.gpu_layers, "mmproj_offload": profile.mmproj_offload,
                  "parallel": profile.parallel, "llama_cpp_expected_alias": profile.alias,
                  "llama_server_executable": str(executable.resolve()), "gguf_dir": str(root),
                  "llama_cpp_attestation_path": str(sidecar),
                  "llama_cpp_expected_build_id": LLAMA_CPP_BUILD_ID,
                  "llama_cpp_expected_executable_sha256": "1c7872a83a1dc2db2334734b15a38540e3a0279e16093d4fb0ef37d40939e387",
                  "llama_cpp_expected_model_sha256": "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12",
                  "llama_cpp_expected_projector_sha256": "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904",
                  "minimum_available_ram_gib": float(local_policy["minimum_available_ram_gib"]),
                  "minimum_free_vram_gib": 2.0,
                  "cuda_minimum_actual_gpu_layers": 1, "cuda_require_full_model_offload": True}
        evidence = _validate_cuda_server_runtime(
            local_resource_snapshot(), config, adapter,
            local_operational_policy_id=LOCAL_STANDARD_ANALYSE_POLICY_ID)
        return {"ready": True, "status": "Ready", "reason": "live server identity, launcher sidecar, CUDA layer offload and projector placement passed the runner gate",
                "listener": listener, "endpoint_healthy": True,
                "attestation_path": str(sidecar), "cuda_evidence": evidence}
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        return {"ready": False, "status": _runtime_status_from_error(message), "reason": message,
                "listener": listener, "endpoint_healthy": True,
                "attestation_path": str(sidecar) if sidecar else None}
    finally:
        # This probe owns a detached server descriptor and never starts or stops
        # the live process. Releasing it cannot terminate the listener.
        adapter.unload()


@dataclass
class ModelSpec:
    key: str
    kind: str                       # blip | hf_local | local openai_compat | zero_shot_detector | florence2 | vlm_grounder | paddleocr | vlm_ocr | clip
    model_id: str
    family: str = ""
    options: Dict[str, Any] = field(default_factory=dict)
    revision: Optional[str] = None              # optional Hub branch, tag, or immutable commit
    input_per_mtok: Optional[float] = None       # USD per million tokens; None = not configured (cost reported as unknown)
    output_per_mtok: Optional[float] = None
    licence: str = "unverified"
    verified: bool = False
    verified_on: str = ""          # ISO date of the check
    source: str = ""               # URL consulted
    note: str = ""
    display_name: str = ""
    architecture: str = "unknown"
    parameter_size: Optional[str] = None
    quantization: Optional[str] = None
    supports_image_input: bool = False
    generation_supported: bool = False
    verification_supported: bool = False

    @property
    def remote(self) -> bool:
        if self.kind in ("anthropic", "gemini"):
            return True
        return self.kind == "openai_compat" and not is_local_url(self.options.get("base_url", "https://api.openai.com/v1"))


def _s(key, kind, mid, **kw) -> ModelSpec:
    return ModelSpec(key, kind, mid, **kw)


_V = "2026-11-03"
_HF = "https://huggingface.co/"

CATALOG: Dict[str, ModelSpec] = {s.key: s for s in [
    # --- baseline / helpers -------------------------------------------------------------------
    _s("blip-base", "blip", "Salesforce/blip-image-captioning-base", family="blip", licence="unverified (not checked)",
       note="caption-only baseline (turn-1 project)", display_name="BLIP Image Captioning Base",
       architecture="BLIP", parameter_size="0.25B", supports_image_input=True, generation_supported=True),
    _s("clip-b32", "clip", CLIP_MODEL, family="clip", licence="unverified (not checked)"),
    # --- local VLMs (open weights) -------------------------------------------------------------
    _s("qwen2.5-vl-3b", "hf_local", "Qwen/Qwen2.5-VL-3B-Instruct", family="qwen2.5-vl", revision="66285546d2b821cf421d4f5eb2576359d3770cd3", options={"max_pixels": 1003520},
       licence="not stated on the model card page: read the repository LICENSE file before any commercial use", verified=True, verified_on=_V,
       source=_HF + "Qwen/Qwen2.5-VL-3B-Instruct", note="card: DocVQA 93.9, TextVQA 79.3, MMMU 53.1 (vendor-reported); memory use is an estimate, not measured here",
       display_name="Qwen2.5-VL-3B-Instruct", architecture="Qwen2.5-VL", parameter_size="3B", supports_image_input=True,
       generation_supported=True, verification_supported=True),
    _s("qwen2.5-vl-7b", "hf_local", "Qwen/Qwen2.5-VL-7B-Instruct", family="qwen2.5-vl", revision="cc594898137f460bfe9f0759e9844b3ce807cfb5", options={"max_pixels": 1003520}, licence="Apache-2.0",
       verified=True, verified_on=_V, source=_HF + "Qwen/Qwen2.5-VL-7B-Instruct",
       note="card (vendor-reported): DocVQA 95.7, ChartQA 87.3, TextVQA 84.9, OCRBench 864, MMMU 58.6; card advises transformers from source for older versions",
       display_name="Qwen2.5-VL-7B-Instruct", architecture="Qwen2.5-VL", parameter_size="7B", supports_image_input=True,
       generation_supported=True, verification_supported=True),
    _s("qwen3-vl-8b", "hf_local", "Qwen/Qwen3-VL-8B-Instruct", family="qwen", licence="Apache-2.0", verified=True, verified_on=_V,
       source=_HF + "Qwen/Qwen3-VL-8B-Instruct", note="exists (listed ~9B params); compatibility with HFLocalVLM NOT tested here (no weights could be downloaded)",
       display_name="Qwen3-VL-8B-Instruct", architecture="Qwen3-VL", parameter_size="8B", supports_image_input=True),
    _s("llava-1.5-7b", "hf_local", "llava-hf/llava-1.5-7b-hf", family="llava", licence="Llama 2 Community License (card metadata: llama2)",
       verified=True, verified_on=_V, source=_HF + "llava-hf/llava-1.5-7b-hf", note="older; useful as a different-lineage verifier; card states no commercial-use summary",
       display_name="LLaVA 1.5 7B", architecture="LLaVA 1.5", parameter_size="7B", supports_image_input=True,
       generation_supported=True, verification_supported=True),
    _s("smolvlm", "hf_local", "HuggingFaceTB/SmolVLM-Instruct", family="smolvlm", revision="bb436dc36521da6d8cf80a8fdeb12e6b2e323f81", options={"params_b": 0.5, "quantization": None},
       licence="Apache-2.0", verified=True, verified_on=_V, source=_HF + "HuggingFaceTB/SmolVLM-Instruct",
       note="small separate-family verifier candidate; evidence quality requires validation",
       display_name="SmolVLM-Instruct", architecture="Idefics3/SmolVLM", parameter_size="0.5B", supports_image_input=True,
       generation_supported=True, verification_supported=True),
    *[_s("gguf-"+k, "llama_cpp", p.original_model_id, family=p.family,
         revision=p.original_revision, verified=False,
         options={"profile_key": k, "model_file": p.model_file, "mmproj_file": p.mmproj_file,
                  "alias": p.alias, "gguf_revision": p.gguf_commit, "experimental": p.experimental,
                  "original_revision": p.original_revision,
                  "gpu_layers": p.gpu_layers, "mmproj_offload": p.mmproj_offload,
                  "parallel": p.parallel, "context_size": p.context_size},
         display_name=f"{p.key} GGUF ({p.quantization})", architecture=p.family,
         parameter_size={"qwen2.5-vl-3b": "3B", "qwen2.5-vl-7b": "7B", "smolvlm": "0.5B"}.get(k),
         quantization=p.quantization, supports_image_input=True,
         generation_supported=True, verification_supported=True)
      for k,p in GGUF_PROFILES.items()],
    # --- detectors / grounding ---------------------------------------------------------------
    _s("owlv2", "zero_shot_detector", "google/owlv2-base-patch16-ensemble", family="detector:owlv2", licence="Apache-2.0", verified=True,
       verified_on=_V, source=_HF + "google/owlv2-base-patch16-ensemble", note="research-intended; card notes web-data bias"),
    _s("grounding-dino-tiny", "zero_shot_detector", "IDEA-Research/grounding-dino-tiny", family="detector:groundingdino", licence="Apache-2.0",
       verified=True, verified_on=_V, source=_HF + "IDEA-Research/grounding-dino-tiny",
       note="queries must be lowercase and end with a period (e.g. 'a cat. a remote control.'); our HFZeroShotGrounder has not been run against it here"),
    _s("florence2-large", "florence2", "microsoft/Florence-2-large", family="detector:florence", licence="MIT", verified=True, verified_on=_V,
       source=_HF + "microsoft/Florence-2-large", options={"trust_remote_code": False},
       note="card requires trust_remote_code=True in every snippet (~0.77B params): opt-in only; Florence2Grounder untested against real weights"),
    # --- OCR -----------------------------------------------------------------------------------
    _s("paddleocr", "paddleocr", "paddleocr", family="ocr", licence="unverified (not checked)", note="optional: pip install paddleocr (needs the PaddlePaddle framework first)"),
]}


# --------------------------------------------------------------------------- #
# Configuration source
# --------------------------------------------------------------------------- #
@dataclass
class RegistryConfig:
    mode: str = "baseline"
    roles: Dict[str, str] = field(default_factory=dict)          # role -> catalogue key
    models: Dict[str, ModelSpec] = field(default_factory=dict)   # user-defined / overridden specs
    max_calls: Optional[int] = None
    max_cost_usd: Optional[float] = None
    profile: str = ""                                            # "" | "laptop-8gb"
    default_quantization: Optional[str] = None                   # applied to local VLM roles that set none explicitly
    strict_quantization: bool = True                             # False: a requested quantization may fall back to full precision (recorded)
    memory_policy: MemoryPolicy = field(default_factory=MemoryPolicy)
    manage_memory: bool = True                                   # False: no residency manager (tests / hosted-only setups)
    verification_strategy: Optional[str] = None                 # None preserves historical role semantics
    verifier_model_id: Optional[str] = None                      # registry key, never a display label
    verification_prompt_version: str = "original-atomic-claim-verification-v2.0.0"
    sequential_model_loading: bool = True
    standard_cpu_mode: bool = False      # explicit non-research CPU-only application path

    def spec(self, key: str) -> ModelSpec:
        if key in self.models:
            return self.models[key]
        if key in CATALOG:
            return CATALOG[key]
        raise KeyError(f"unknown model {key!r}; known: {sorted({*CATALOG, *self.models})}")


def _standard_cpu_spec(cfg: RegistryConfig, key: str) -> ModelSpec:
    """Resolve an installed local adapter explicitly onto CPU for Standard mode."""
    spec = cfg.spec(key)
    if not cfg.standard_cpu_mode:
        return spec
    if spec.kind == "hf_local":
        return replace(spec, options={**spec.options, "device": "cpu", "quantization": None,
                                      "cpu_offload": False, "local_files_only": True})
    if spec.kind == "blip":
        return replace(spec, options={**spec.options, "device": "cpu", "local_files_only": True})
    if spec.kind == "llama_cpp" and spec.options.get("profile_key") == "qwen2.5-vl-3b-cpu":
        return replace(spec, options={**spec.options, "execution_mode": "cpu",
                                      "port": 8094, "attach_existing_server": False,
                                      "local_files_only": True})
    return spec


def _spec_from_dict(key: str, d: Mapping[str, Any]) -> ModelSpec:
    pr = d.get("pricing_usd_per_mtok") or {}
    return ModelSpec(key, d["kind"], d["model_id"], family=d.get("family", ""), options=dict(d.get("options", {})),
                     revision=d.get("revision"), input_per_mtok=pr.get("input"), output_per_mtok=pr.get("output"), licence=d.get("licence", "unverified"),
                     verified=bool(d.get("verified", False)), verified_on=d.get("verified_on", ""), source=d.get("source", ""),
                     note=d.get("note", ""), display_name=d.get("display_name", ""),
                     architecture=d.get("architecture", "unknown"), parameter_size=d.get("parameter_size"),
                     quantization=d.get("quantization"), supports_image_input=bool(d.get("supports_image_input", False)),
                     generation_supported=bool(d.get("generation_supported", False)),
                     verification_supported=bool(d.get("verification_supported", False)))


def config_from_env(env: Optional[Mapping[str, str]] = None, path: Optional[str] = None) -> RegistryConfig:
    """Build a config from a JSON file (``EAIC_MODELS_CONFIG``) and environment overrides. Never reads keys."""
    detect_hardware_defaults = env is None
    env = os.environ if env is None else env
    cfg = RegistryConfig(mode=env.get("EAIC_MODE", "baseline"))
    p = path or env.get("EAIC_MODELS_CONFIG")
    if p and os.path.exists(p):
        raw = json.load(open(p))
        cfg.mode = raw.get("mode", cfg.mode)
        cfg.roles.update(raw.get("roles", {}))
        for k, d in (raw.get("models") or {}).items():
            cfg.models[k] = _spec_from_dict(k, d)
        cfg.max_calls = raw.get("max_calls", cfg.max_calls)
        cfg.max_cost_usd = raw.get("max_cost_usd", cfg.max_cost_usd)
        if isinstance(raw.get("verification"), Mapping):
            verification = VerificationConfiguration.from_mapping(raw["verification"])
            cfg.verification_strategy = verification.strategy if verification.enabled else "disabled"
            cfg.verifier_model_id = verification.verifier_model_id
            cfg.verification_prompt_version = verification.prompt_version
            cfg.sequential_model_loading = verification.sequential_model_loading
    if cfg.mode not in MODES:
        cfg.mode = "local"
    if env.get("EAIC_LOCAL_MODEL"):
        k = env["EAIC_LOCAL_MODEL"]
        if k in CATALOG or k in cfg.models:
            cfg.roles["local"] = k
        else:                                                # treat as a HF model id
            cfg.models["local"] = ModelSpec("local", "hf_local", k, options={})
            cfg.roles["local"] = "local"
    if env.get("EAIC_LOCAL_QUANT") and "local" in cfg.roles:
        spec = cfg.spec(cfg.roles["local"])
        cfg.models[spec.key] = ModelSpec(**{**spec.__dict__, "options": {**spec.options, "quantization": env["EAIC_LOCAL_QUANT"]}})
    if env.get("EAIC_VERIFIER_MODEL"):
        cfg.roles["verifier"] = env["EAIC_VERIFIER_MODEL"]
    cfg.profile = env.get("EAIC_PROFILE", cfg.profile).lower()
    if cfg.profile == "laptop-8gb":
        cfg.default_quantization = "4bit"                         # 3B-class VLMs do not fit 8 GB in bf16 (estimate ~7.9 GB)
    elif cfg.profile:
        raise ValueError(f"unknown EAIC_PROFILE {cfg.profile!r}; known: 'laptop-8gb'")
    if env.get("EAIC_LOCAL_QUANT_DEFAULT"):
        cfg.default_quantization = None if env["EAIC_LOCAL_QUANT_DEFAULT"].lower() == "none" else env["EAIC_LOCAL_QUANT_DEFAULT"]
    elif detect_hardware_defaults and not cfg.default_quantization:
        backend = default_backend()
        total = gb(backend.total())
        if backend.has_cuda() and total is not None and total <= 10.0:
            cfg.default_quantization = "4bit"
    cfg.strict_quantization = env.get("EAIC_QUANT_STRICT", "1").strip().lower() not in ("0", "false", "no")
    cfg.memory_policy = MemoryPolicy.from_env(dict(env))
    if env.get("EAIC_MAX_CALLS"):
        cfg.max_calls = int(env["EAIC_MAX_CALLS"])
    if env.get("EAIC_MAX_COST_USD"):
        cfg.max_cost_usd = float(env["EAIC_MAX_COST_USD"])
    return cfg


# --------------------------------------------------------------------------- #
# Construction (lazy: no weights, no network)
# --------------------------------------------------------------------------- #
def make_vlm(spec: ModelSpec, default_quantization: Optional[str] = None, strict_quantization: bool = True) -> VisionLanguageModel:
    o = dict(spec.options)
    if spec.remote:
        raise ValueError("hosted inference is disabled; select baseline or a local model")
    if spec.kind == "hf_local":
        # A selected registry model must be installed locally. Loading never
        # falls through to a Hub download; installation is a separate action.
        o.setdefault("local_files_only", True)
        if default_quantization and "quantization" not in o:
            o["quantization"] = default_quantization
        o.setdefault("require_quantization", strict_quantization)
    pricing = Pricing(spec.input_per_mtok, spec.output_per_mtok)
    fam = spec.family or None
    if spec.kind == "blip":
        model = BlipVLM(device=o.get("device"), local_files_only=bool(o.get("local_files_only", True)))
        model.registry_key = spec.key
        model.checkpoint_identity = checkpoint_record(spec)
        return model
    if spec.kind == "hf_local":
        model = HFLocalVLM(spec.model_id, family=fam, revision=spec.revision, **{k: v for k, v in o.items()
                                                         if k in ("device", "dtype", "quantization", "max_pixels", "min_pixels",
                                                                  "trust_remote_code", "grounding", "require_quantization", "params_b",
                                                                  "attn_implementation", "cpu_offload", "cpu_ram_reserve_gb",
                                                                  "offload_folder", "vram_reserve_gb", "local_files_only", "cache_dir")})
        model.registry_key = spec.key
        model.checkpoint_identity = checkpoint_record(spec)
        return model
    if spec.kind == "llama_cpp":
        profile = GGUF_PROFILES[o["profile_key"]]
        root = o.get("gguf_dir") or os.environ.get("EAIC_GGUF_DIR", "models/gguf")
        cpu_profile = profile.execution_mode == "cpu"
        if cpu_profile:
            from .standard_cpu_policy import load_cpu_gguf_profile, resolve_cpu_gguf_server_executable
            cpu_config = load_cpu_gguf_profile()
            exe = o.get("llama_server_executable") or resolve_cpu_gguf_server_executable(cpu_config)
            root = o.get("gguf_dir") or str(Path(__file__).resolve().parents[1] / "models" / "gguf")
        else:
            cpu_config = {}
            exe = o.get("llama_server_executable") or os.environ.get("EAIC_LLAMA_SERVER", "llama-server.exe")
        server = shared_server(exe, os.path.join(root, profile.model_file), os.path.join(root, profile.mmproj_file),
            port=int(o.get("port", profile.server_port)),
            alias=profile.alias, context_size=int(o.get("context_size", profile.context_size)),
            gpu_layers=int(o.get("gpu_layers", profile.gpu_layers)),
            mmproj_offload=bool(o.get("mmproj_offload", profile.mmproj_offload)),
            parallel=int(o.get("parallel", profile.parallel)),
            execution_mode="cpu" if cpu_profile else "cuda",
            device=(cpu_config.get("server", {}).get("device") if cpu_profile else None),
            mmproj_device=(cpu_config.get("server", {}).get("mmproj_device") if cpu_profile else None),
            kv_offload=(bool(cpu_config.get("server", {}).get("kv_offload", False)) if cpu_profile else True),
            threads=(int(cpu_config.get("server", {}).get("threads", 8)) if cpu_profile else None),
            batch_size=(int(cpu_config.get("server", {}).get("batch_size", 512)) if cpu_profile else None),
            ubatch_size=(int(cpu_config.get("server", {}).get("ubatch_size", 128)) if cpu_profile else None))
        model = LlamaCppVLM(server, profile.original_model_id, family=profile.family)
        model.attach_existing_server = bool(o.get("attach_existing_server", False))
        model.registry_key = spec.key
        model.checkpoint_identity = checkpoint_record(spec)
        model.revision = profile.original_revision
        return model
    if spec.kind == "openai_compat":
        return OpenAICompatibleVLM(spec.model_id, base_url=o.get("base_url", "https://api.openai.com/v1"), api_key_env=o.get("api_key_env"),
                                   pricing=pricing, family=fam, max_tokens_param=o.get("max_tokens_param"), extra_body=o.get("extra_body"))
    raise ValueError(f"{spec.key}: {spec.kind!r} is not a language-model kind")


def make_grounder(spec: ModelSpec) -> Grounder:
    if spec.kind == "zero_shot_detector":
        options = {k: v for k, v in spec.options.items()
                   if k in ("device", "threshold", "local_files_only", "cache_dir", "revision")}
        options.setdefault("local_files_only", True)
        return HFZeroShotGrounder(spec.model_id, **options)
    if spec.kind == "florence2":
        return Florence2Grounder(spec.model_id, trust_remote_code=bool(spec.options.get("trust_remote_code", False)))
    raise ValueError(f"{spec.key}: {spec.kind!r} is not a grounder kind")


@dataclass
class RoleStatus:
    role: str
    model: str
    kind: str
    ready: bool
    reason: str
    remote: bool = False
    needs_user_action: str = ""
    hardware: Dict[str, Any] = field(default_factory=dict)
    status: str = "configured"

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ToolboxReport:
    mode: str
    roles: List[RoleStatus] = field(default_factory=list)
    messages: List[str] = field(default_factory=list)
    hardware: Dict[str, Any] = field(default_factory=dict)
    failure: Optional[Dict[str, str]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "roles": [r.to_dict() for r in self.roles], "messages": self.messages,
                "hardware": self.hardware, "failure": self.failure}


def default_roles(mode: str, cfg: RegistryConfig) -> Dict[str, str]:
    """Role -> catalogue key for a mode, honouring explicit assignments in ``cfg.roles``."""
    r = {"clip": "clip-b32"}
    local = cfg.roles.get("local", "qwen2.5-vl-3b")
    if mode == "baseline":
        r["generator"] = "blip-base"
    elif mode == "local":
        r.update(generator=local, grounder="owlv2")
    else:
        raise ValueError(f"unknown mode {mode!r}; choose from {MODES}")
    r.update({k: v for k, v in cfg.roles.items() if k in ROLES})        # explicit role assignment wins
    return r


def generation_model_keys(mode: str = "local") -> List[str]:
    """Registry-driven generation choices; UI code must not maintain a second list."""
    return [key for key, spec in CATALOG.items()
            if spec.generation_supported and (mode != "local" or spec.kind != "blip")]


def verification_model_keys() -> List[str]:
    """Only models with a registered local image+structured-claim execution path."""
    return [key for key, spec in CATALOG.items()
            if spec.verification_supported and spec.supports_image_input and spec.kind in {"hf_local"}]


def checkpoint_record(spec: ModelSpec) -> Dict[str, Any]:
    """Stable resolved model identity, excluding mutable aliases and quantization."""
    source_revision = (spec.options.get("original_revision") or spec.revision
                       if spec.options.get("gguf_revision") else spec.revision)
    return {"registry_key": spec.key, "model_id": spec.model_id,
            "revision": source_revision or "unversioned",
            "family": spec.family, "architecture": spec.architecture,
            "backend": spec.kind, "quantization": spec.quantization or spec.options.get("quantization")}


def _local_hf_snapshot_path(model_id: str, revision: Optional[str],
                            cache_dir: Optional[str] = None) -> Optional[Path]:
    """Resolve an exact local Hub cache snapshot; never use network access."""
    try:
        from .vision_models import resolve_cached_hf_snapshot
        return Path(resolve_cached_hf_snapshot(model_id, cache_dir=cache_dir, revision=revision))
    except Exception:
        return None


def _snapshot_runtime_files(path: Path) -> Tuple[bool, str]:
    """Check files required to load an image VLM, not optional Hub metadata."""
    try:
        files = {item.name.lower() for item in path.iterdir() if item.is_file()}
    except OSError as exc:
        return False, f"cannot inspect cached snapshot: {type(exc).__name__}: {exc}"
    has_config = "config.json" in files
    has_weights = any(name.endswith((".safetensors", ".bin", ".pt")) and
                      not name.endswith(".index.json") for name in files)
    has_weight_index = any(name.endswith((".safetensors.index.json", ".bin.index.json")) for name in files)
    has_processor = any(name in files for name in ("preprocessor_config.json", "processor_config.json",
                                                     "image_processor_config.json"))
    has_tokenizer = any(name in files for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json",
                                                    "spiece.model", "sentencepiece.bpe.model", "tokenizer.model"))
    missing = [label for label, ok in (("config.json", has_config),
                                        ("model weights or weight index", has_weights or has_weight_index),
                                        ("image processor config", has_processor),
                                        ("tokenizer files", has_tokenizer)) if not ok]
    if missing:
        return False, "incomplete local model snapshot; missing " + ", ".join(missing)
    return True, ""


def _cached_hf_snapshot(spec: ModelSpec, cache_dir: Optional[str] = None) -> Tuple[bool, str, str]:
    """Offline-only check for model weights, tokenizer and image processor."""
    path: Optional[Path] = None
    hub_error = ""
    try:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(repo_id=spec.model_id, revision=spec.revision,
                                      cache_dir=cache_dir, local_files_only=True))
    except Exception as exc:  # local_files_only is mandatory; this call never downloads
        hub_error = f"{type(exc).__name__}: {str(exc)[:220]}"
        path = _local_hf_snapshot_path(spec.model_id, spec.revision, cache_dir)
    if path is None:
        return False, "not installed locally", (hub_error or "no matching local snapshot or cache ref was found")
    if not path.is_dir():
        return False, "unresolved local installation", f"resolved snapshot path is not a directory: {path}"
    complete, reason = _snapshot_runtime_files(path)
    if not complete:
        return False, "incomplete local model snapshot", f"{reason}; path={path}"
    detail = str(path.resolve())
    if hub_error:
        detail += " (resolved from local snapshot; optional repository metadata was incomplete)"
    return True, "installed locally", detail


def _resolved_snapshot_revision(snapshot_path: str) -> Optional[str]:
    """Extract a Hub commit ID only from the canonical ``snapshots/<sha>`` layout."""
    path = Path(snapshot_path)
    if path.parent.name == "snapshots" and re.fullmatch(r"[0-9a-fA-F]{40}", path.name):
        return path.name.lower()
    return None


def _owned_generator_release_vram_credit(spec: ModelSpec) -> Optional[Dict[str, Any]]:
    """Estimate free VRAM after releasing an app-owned GGUF server; never credit external servers."""
    if spec.kind != "llama_cpp":
        return None
    profile = GGUF_PROFILES[spec.options["profile_key"]]
    if profile.execution_mode == "cpu":
        return None
    root = Path(spec.options.get("gguf_dir") or os.environ.get("EAIC_GGUF_DIR", "models/gguf"))
    server = shared_server(os.environ.get("EAIC_LLAMA_SERVER", "llama-server.exe"),
        root / profile.model_file, root / profile.mmproj_file, alias=profile.alias,
        context_size=profile.context_size, gpu_layers=profile.gpu_layers,
        mmproj_offload=profile.mmproj_offload, parallel=profile.parallel)
    owned = bool(server.process and server.process.poll() is None)
    status = server.status()
    if not owned or not status.get("running") or status.get("process_gpu_memory_mib") is None:
        return None
    backend = default_backend()
    total_gib, free_gib = gb(backend.total()), gb(backend.free())
    if total_gib is None or free_gib is None:
        return None
    reclaimable = max(0.0, float(status["process_gpu_memory_mib"]) / 1024.0)
    return {"available_vram_gib_after_owned_generator_release": min(total_gib, free_gib + reclaimable),
            "currently_free_vram_gib": free_gib, "estimated_reclaimable_server_vram_gib": reclaimable,
            "basis": "owned llama-server process telemetry; estimates only; runtime residency manager must recheck before model load"}


def _registry_model_status_details(key: str, *, cfg: Optional[RegistryConfig] = None,
                                  generator_key: Optional[str] = None,
                                  resource_snapshot: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Describe support, installation and current hardware compatibility without loading weights or networking."""
    cfg = cfg or RegistryConfig(mode="local")
    spec = _standard_cpu_spec(cfg, key)
    result: Dict[str, Any] = {
        **checkpoint_record(spec), "display_name": spec.display_name or spec.key,
        "execution_mode": "cpu" if cfg.standard_cpu_mode else "model_default",
        "supports_image_input": spec.supports_image_input,
        "supported_for_generation": spec.generation_supported,
        "supported_for_verification": spec.verification_supported,
        "supported_backend": ("Transformers local" if spec.kind == "hf_local" else
                              "llama.cpp local" if spec.kind == "llama_cpp" else spec.kind),
        "licence": spec.licence, "source": spec.source, "note": spec.note,
        "installation_status": "unknown", "compatibility_status": "not_checked",
        "installed": False, "compatible": False, "resource_requirements": {},
    }
    if spec.kind == "llama_cpp":
        profile_for_mode = GGUF_PROFILES.get(spec.options.get("profile_key"))
        if (not cfg.standard_cpu_mode and profile_for_mode is not None
                and profile_for_mode.execution_mode == "cpu"):
            result.update(installed=False, installation_status="Standard CPU profile only",
                compatibility_status="CPU GGUF is not a research runtime",
                reason="The Qwen3B CPU-only GGUF profile is restricted to non-research Standard mode; Official Research retains its CUDA-required runtime gate.",
                runnable_for_generation=False, server_runtime_status="Blocked outside Standard CPU",
                server_runtime_ready=False, hardware_readiness="Wrong analysis mode",
                selectable_for_verification=False)
            return result
        if cfg.standard_cpu_mode:
            if spec.options.get("profile_key") != "qwen2.5-vl-3b-cpu":
                result.update(installed=False, installation_status="Not enabled for Standard CPU",
                              compatibility_status="no registered CPU-only GGUF profile",
                              reason="This GGUF entry has no separately validated Standard CPU profile; CUDA research validation remains separate.",
                              runnable_for_generation=False, server_runtime_status="Not applicable to Standard CPU",
                              server_runtime_ready=False, hardware_readiness="Unsupported CPU backend",
                              selectable_for_verification=False)
                return result
            from .standard_cpu_policy import (estimate_cpu_gguf_working_set,
                load_cpu_gguf_profile, resolve_cpu_gguf_server_executable,
                verify_cpu_gguf_assets, verify_cpu_gguf_executable,
                evaluate_standard_cpu_resources, evaluate_standard_cpu_request_resources)
            cpu = load_cpu_gguf_profile()
            base = Path(__file__).resolve().parents[1]
            root = Path(os.environ.get("EAIC_GGUF_DIR", str(base / "models" / "gguf"))).resolve()
            model_path = (root / Path(cpu["assets"]["model_path"]).name).resolve()
            projector_path = (root / Path(cpu["assets"]["projector_path"]).name).resolve()
            executable = resolve_cpu_gguf_server_executable(cpu)
            executable_check = verify_cpu_gguf_executable(executable, cpu)
            assets_check = verify_cpu_gguf_assets(model_path, projector_path, cpu)
            integrity_model = _gguf_asset_readiness(model_path)
            integrity_projector = _gguf_asset_readiness(projector_path)
            profile = GGUF_PROFILES["qwen2.5-vl-3b-cpu"]
            server = shared_server(executable, model_path, projector_path,
                alias=profile.alias, port=profile.server_port, context_size=profile.context_size,
                gpu_layers=0, mmproj_offload=False, parallel=1, execution_mode="cpu",
                device="none", mmproj_device="none", kv_offload=False,
                threads=int(cpu["server"]["threads"]), batch_size=int(cpu["server"]["batch_size"]),
                ubatch_size=int(cpu["server"]["ubatch_size"]))
            snapshot = dict(resource_snapshot) if resource_snapshot is not None else local_cpu_resource_snapshot()
            estimate = estimate_cpu_gguf_working_set(model_path, projector_path, cpu) if assets_check.get("ready") else None
            listener = _listener_process_info(profile.server_port)
            running = bool(server.process is not None and server.process.poll() is None)
            owned_listener = bool(running and listener.get("listening") and
                listener.get("pid") == (server.process_identity or {}).get("pid") and
                listener.get("process_create_time_epoch") == (server.process_identity or {}).get("process_create_time_epoch") and
                str(listener.get("executable_path", "")).casefold() == str(executable.resolve()).casefold() and
                server._is_standard_cpu_qwen3b_profile() and server._cpu_commandline_valid(listener.get("cmdline")))
            endpoint_readiness = (server.cpu_endpoint_readiness(listener) if owned_listener else
                                  {"ready": False, "reason": "the Standard CPU listener is not the exact application-owned process"})
            if owned_listener:
                snapshot = local_cpu_resource_snapshot(listener.get("pid"))
                admission = evaluate_standard_cpu_request_resources(
                    snapshot, server_process_rss_gib=snapshot.get("server_process_rss_gib"))
            else:
                admission = evaluate_standard_cpu_resources(snapshot)
            if not assets_check.get("ready"):
                admission = {"ready": False, "blockers": [assets_check.get("reason", "GGUF assets are not verified")]}
            receipt = getattr(server, "last_successful_cpu_image_smoke", None)
            receipt_matches = bool(receipt and owned_listener and
                receipt.get("pid") == listener.get("pid") and
                receipt.get("process_create_time_epoch") == listener.get("process_create_time_epoch") and
                receipt.get("executable_sha256") == executable_check.get("sha256") and
                receipt.get("model_sha256") == (assets_check.get("files") or [{}])[0].get("sha256") and
                receipt.get("projector_sha256") == (assets_check.get("files") or [{}, {}])[1].get("sha256"))
            occupied_unknown = bool(listener.get("listening") and not owned_listener)
            ready_files = bool(executable_check.get("ready") and assets_check.get("ready") and
                               integrity_model.get("ready") and integrity_projector.get("ready"))
            runnable = bool(ready_files and admission.get("ready") and owned_listener and endpoint_readiness.get("ready") and not occupied_unknown)
            reason = ("Port 8094 is occupied by a process not owned by this TAVCI session; it will not be attached to." if occupied_unknown else
                      "; ".join(admission.get("blockers", [])) if ready_files and not admission.get("ready") else
                      "Start the Standard CPU Qwen server from this application; external listeners are never adopted." if ready_files and not listener.get("listening") else
                      str(endpoint_readiness.get("reason")) if owned_listener and not endpoint_readiness.get("ready") else
                      str(executable_check.get("reason") or assets_check.get("reason") or "GGUF CPU runtime is not verified"))
            result.update(installed=ready_files,
                compatible=bool(ready_files and admission.get("ready")),
                installation_status="Installed and hash-verified" if ready_files else "Missing or identity mismatch",
                compatibility_status="compatible CPU profile" if ready_files else "CPU runtime incompatible",
                reason=reason, runnable_for_generation=runnable,
                server_runtime_status=("Ready" if runnable else
                    "Unhealthy endpoint or wrong alias" if owned_listener and not endpoint_readiness.get("ready") else
                    "Unknown listener refused" if occupied_unknown else
                    "Not started" if ready_files else "Unavailable"),
                server_runtime_ready=bool(owned_listener and endpoint_readiness.get("ready")),
                endpoint_health_status="Healthy; expected alias served" if endpoint_readiness.get("ready") else
                    "Not started" if not listener.get("listening") and not running else
                    str(endpoint_readiness.get("reason") or "Not verified"),
                server_running=bool(owned_listener),
                endpoint_model_alias=endpoint_readiness.get("alias"),
                server_runtime_reason=reason, hardware_readiness=(
                    "Ready" if admission.get("ready") else
                    "Memory telemetry unavailable" if any(
                        marker in str(item).lower() for item in admission.get("blockers", [])
                        for marker in ("telemetry is missing", "telemetry is invalid", "timestamp is missing",
                                       "timestamp is invalid", "telemetry is stale")) else
                    "Insufficient RAM" if any("below the standard cpu prelaunch floor" in str(item).lower()
                        for item in admission.get("blockers", [])) else "Blocked"),
                resource_requirements={"status":"standard_cpu_preflight", "current_snapshot":snapshot,
                    "estimated_cpu_working_set_gib":(estimate or {}).get("estimated_cpu_working_set_gib"),
                    "estimated_complete_operation_system_ram_delta_gb":0.0,
                    "minimum_start_available_ram_gib":None,
                    "prelaunch_minimum_available_ram_gib":None,
                    "memory_estimate_is_informational":True,
                    "windows_ram_reserve_gib_informational":3.0,
                    "reserve_is_admission_gate":False,
                    "minimum_available_ram_gib":None,"windows_ram_reserve_gib":3.0,
                    "cuda_required":False,"gpu_vram_required":False,"admission":admission},
                model_integrity=integrity_model, projector_integrity=integrity_projector,
                model_integrity_status=integrity_model.get("status"), projector_integrity_status=integrity_projector.get("status"),
                local_model_path=str(model_path), local_projector_path=str(projector_path), executable_path=str(executable),
                executable_identity=executable_check, cpu_asset_identity=assets_check,
                server_pid=listener.get("pid") if owned_listener else None,
                server_process_identity=server.process_identity if owned_listener else None,
                endpoint_url=f"http://127.0.0.1:{profile.server_port}", model_alias=profile.alias,
                execution_mode="cpu", selectable_for_verification=bool(runnable and spec.verification_supported),
                verification_readiness_status="Ready" if runnable else reason,
                last_successful_cpu_image_smoke=receipt if receipt_matches else None,
                start_enabled=bool(ready_files and admission.get("ready") and not listener.get("listening") and not running),
                supported_for_verification=spec.verification_supported)
            return result
        profile = GGUF_PROFILES[spec.options["profile_key"]]
        root = Path(os.environ.get("EAIC_GGUF_DIR", "models/gguf"))
        model_path, projector_path = root / profile.model_file, root / profile.mmproj_file
        app_mode = spec.options.get("application_analysis_mode")
        try:
            minimum_ram_gib = minimum_ram_for_model(spec.key, application_analysis_mode=app_mode)
            resource_policy_error = None
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            minimum_ram_gib = DEFAULT_MINIMUM_RAM_GIB
            resource_policy_error = f"local Analyse RAM policy unavailable or invalid ({type(exc).__name__})"
        port = int(spec.options.get("port", 8091))
        executable = resolve_llama_server_executable(
            spec.options.get("llama_server_executable") or os.environ.get("EAIC_LLAMA_SERVER", "llama-server.exe"))
        server = shared_server(executable, model_path, projector_path, alias=profile.alias,
                               port=port,
                               context_size=profile.context_size, gpu_layers=profile.gpu_layers,
                               mmproj_offload=profile.mmproj_offload, parallel=profile.parallel)
        # The UI may supply the exact snapshot it displays so the readiness
        # decision and the adjacent hardware summary cannot disagree because
        # they sampled the machine at different points in a Streamlit rerun.
        snapshot = (dict(resource_snapshot) if resource_snapshot is not None
                    else local_resource_snapshot())
        installed = model_path.is_file() and projector_path.is_file()
        ram_gib = snapshot.get("host_ram_available_gib")
        vram_gib = snapshot.get("gpu_vram_free_gib")
        resource_ok = (resource_policy_error is None and snapshot.get("gpu_available") is True
                       and type(ram_gib) in (int, float) and math.isfinite(float(ram_gib))
                       and float(ram_gib) >= minimum_ram_gib
                       and type(vram_gib) in (int, float) and math.isfinite(float(vram_gib))
                       and float(vram_gib) >= 2.0)
        model_integrity = _gguf_asset_readiness(model_path)
        projector_integrity = _gguf_asset_readiness(projector_path)
        server_status = server.status()
        current_listener = _listener_process_info(port)
        if app_mode in {"engineering_preview", "official_research"}:
            from .llama_application_runtime_bridge_v1 import (load_current_app_runtime,
                load_identity_config, load_approval_registry, validate_runtime_record)
            identity_config = load_identity_config()
            live_process = server_status.get("process_identity") or {}
            owned_child = bool(server.process is not None and server.process.poll() is None)
            listener_matches_owned = bool(
                owned_child and current_listener.get("listening")
                and live_process.get("pid") == current_listener.get("pid")
                and live_process.get("process_create_time_epoch") == current_listener.get("process_create_time_epoch")
                and str(live_process.get("executable_path", "")).casefold() == str(executable.resolve()).casefold())
            endpoint_ok = False
            if listener_matches_owned:
                adapter = LlamaCppVLM(server, profile.original_model_id, family=profile.family)
                adapter.attach_existing_server = True
                try:
                    endpoint_ok, _endpoint_reason = adapter.available()
                finally:
                    adapter.unload()
            live = {
                "endpoint_health": bool(endpoint_ok), "served_alias": profile.alias if endpoint_ok else None,
                "host": "127.0.0.1", "port": port,
                "process": {"running": bool(server_status.get("running")), "owned_by_application": owned_child,
                            "pid": live_process.get("pid"),
                            "executable_path": live_process.get("executable_path"),
                            "process_create_time_epoch": live_process.get("process_create_time_epoch"),
                            "executable_sha256": _cached_file_sha256(str(executable.resolve()), int(executable.stat().st_size),
                                int(executable.stat().st_mtime_ns), int(getattr(executable.stat(), "st_ctime_ns", 0)))
                                if executable.is_file() else None},
                "listener": {"pid": current_listener.get("pid"),
                             "executable_path": current_listener.get("executable_path"),
                             "process_create_time_epoch": current_listener.get("process_create_time_epoch")},
                "expected_executable_path": str(executable.resolve()),
            }
            verification_ready = bool(cfg.verification_strategy in {"self", "cross_model"})
            app_resources = {**snapshot, "windows_ram_reserve_gib": 3.0}
            runtime_status = validate_runtime_record(load_current_app_runtime(), live=live,
                resources=app_resources, verification_ready=verification_ready, mode=app_mode,
                identity_config=identity_config, approval_registry=load_approval_registry())
            runtime_status.update(status="Ready" if runtime_status.get("ready") else "Application runtime blocked",
                                  reason="application-owned bridge v1 runtime evidence and current live identity passed" if runtime_status.get("ready") else
                                  "; ".join(runtime_status.get("blockers", [])), endpoint_healthy=bool(endpoint_ok),
                                  attestation_path="current application runtime v4 record")
        else:
            runtime_status = _inspect_qwen3b_runtime(profile, executable, model_path, projector_path)
        server_running = bool(current_listener.get("listening"))
        blockers = []
        if not installed:
            blockers.append("configured GGUF model/projector files are missing")
        if not executable.is_file():
            blockers.append(f"llama-server executable is missing: {executable}")
        if not model_integrity.get("ready"):
            blockers.append("model identity: " + str(model_integrity.get("reason")))
        if not projector_integrity.get("ready"):
            blockers.append("projector identity: " + str(projector_integrity.get("reason")))
        if resource_policy_error:
            blockers.append(resource_policy_error)
        if (type(ram_gib) not in (int, float) or not math.isfinite(float(ram_gib))
                or float(ram_gib) < minimum_ram_gib):
            blockers.append("available host RAM is unknown or below the required "
                            f"{minimum_ram_gib:.1f} GiB"
                            if type(ram_gib) not in (int, float) or not math.isfinite(float(ram_gib))
                            else f"available host RAM is {float(ram_gib):.2f} GiB; {minimum_ram_gib:.1f} GiB is required")
        if snapshot.get("gpu_available") is not True:
            blockers.append("PyTorch CUDA availability is false or unknown")
        if (type(vram_gib) not in (int, float) or not math.isfinite(float(vram_gib))
                or float(vram_gib) < 2.0):
            blockers.append("free VRAM is unknown or below the required 2 GiB"
                            if type(vram_gib) not in (int, float) or not math.isfinite(float(vram_gib))
                            else f"free VRAM is {float(vram_gib):.2f} GiB; 2 GiB is required")
        if not runtime_status.get("ready"):
            blockers.append(str(runtime_status.get("reason") or runtime_status.get("status") or "runtime readiness is unknown"))
        compatible = bool(installed and executable.is_file() and resource_ok and model_integrity.get("ready")
                          and projector_integrity.get("ready") and runtime_status.get("ready"))
        if compatible:
            compatibility_status = "ready"
        elif not resource_ok:
            compatibility_status = "resource gate failed"
        elif not model_integrity.get("ready") or not projector_integrity.get("ready"):
            compatibility_status = "model/projector identity failed"
        elif not executable.is_file():
            compatibility_status = "server executable missing"
        else:
            compatibility_status = runtime_status.get("status", "Unknown")
        result.update(installed=installed, installation_status=("model and projector present" if installed else "model/projector missing"),
                      server_running=server_running, server_pid=current_listener.get("pid"),
                      server_process_identity=current_listener,
                      endpoint_health_status=("Healthy; expected alias served" if runtime_status.get("endpoint_healthy") else
                                              "Not established"),
                      server_runtime_status=runtime_status.get("status", "Unknown"),
                      server_runtime_ready=bool(runtime_status.get("ready")),
                      server_runtime_reason=runtime_status.get("reason", ""),
                      server_runtime_evidence=runtime_status.get("cuda_evidence", {}),
                      attestation_path=runtime_status.get("attestation_path"),
                      model_integrity=model_integrity, projector_integrity=projector_integrity,
                      model_integrity_status=model_integrity.get("status", "Unknown"),
                      projector_integrity_status=projector_integrity.get("status", "Unknown"),
                      compatibility_status=compatibility_status,
                      compatible=compatible, local_model_path=str(model_path.resolve()) if model_path.exists() else str(model_path),
                      projector_path=str(projector_path.resolve()) if projector_path.exists() else str(projector_path),
                      executable_path=str(executable.resolve()) if executable.exists() else str(executable),
                      resource_requirements={"current_snapshot": snapshot, "required_free_vram_gib": 2.0,
                                             "minimum_available_ram_gib": minimum_ram_gib,
                                             "minimum_windows_ram_reserve_gib": 3.0,
                                             "ram_policy_id": (LOCAL_STANDARD_ANALYSE_POLICY_ID
                                                               if minimum_ram_gib == 3.0 else "default-local-model-policy")},
                      reason="; ".join(dict.fromkeys(blockers)))
        return result
    if spec.kind not in {"hf_local", "blip"}:
        result.update(installation_status="not_available_for_cross_model_verification",
                      compatibility_status="unsupported verification backend",
                      reason="Only the implemented local Transformers image VLM path is currently offered for cross-model verification.")
        return result
    installed, install_state, install_detail = _cached_hf_snapshot(spec, cfg.models.get(key, spec).options.get("cache_dir"))
    result.update(installed=installed, installation_status=install_state, local_snapshot=install_detail)
    if installed:
        result["resolved_snapshot_revision"] = _resolved_snapshot_revision(install_detail)
    if not installed:
        result.update(compatibility_status="unavailable", reason=install_detail or install_state)
        return result
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        result.update(compatibility_status="missing runtime dependencies",
                      reason="torch and a recent transformers installation are required")
        return result
    model_spec = replace(spec, options={**spec.options, "local_files_only": True,
                       "device": (_standard_cpu_spec(cfg, key).options.get("device") or
                                  ("cuda" if generator_key else None)),
                       "quantization": spec.options.get("quantization", cfg.default_quantization),
                       "vram_reserve_gb": cfg.memory_policy.vram_reserve_gb,
                       "cpu_ram_reserve_gb": cfg.memory_policy.ram_reserve_gb})
    sequential_credit = (_owned_generator_release_vram_credit(cfg.spec(generator_key))
                         if generator_key and cfg.sequential_model_loading else None)
    try:
        if spec.kind == "blip" and (importlib.util.find_spec("torch") is None or
                                     importlib.util.find_spec("transformers") is None):
            result.update(compatibility_status="missing runtime dependencies",
                          reason="torch and transformers are required")
            return result
        model = make_vlm(model_spec, cfg.default_quantization, cfg.strict_quantization)
        if isinstance(model, HFLocalVLM):
            adapter_ok, adapter_reason = _check_local_hf_adapter_path(model)
            result["adapter_compatibility"] = adapter_reason
            if not adapter_ok:
                result.update(compatibility_status="unsupported local model adapter",
                              reason=adapter_reason, resource_requirements={})
                return result
        hw = model_hardware_preflight(model, cfg.memory_policy, include_alternatives=False,
            available_vram_gb=(sequential_credit or {}).get("available_vram_gib_after_owned_generator_release"),
            standard_cpu_mode=cfg.standard_cpu_mode)
    except Exception as exc:
        result.update(compatibility_status="incompatible", reason=f"hardware/runtime check failed: {type(exc).__name__}: {str(exc)[:180]}")
        return result
    result["resource_requirements"] = hw
    effective_quant = model_spec.options.get("quantization")
    result["quantization"] = effective_quant or "none (full precision requested)"
    if sequential_credit:
        result["resource_requirements"]["sequential_release_estimate"] = sequential_credit
    result["compatible"] = bool(hw.get("can_load", False))
    required_ram = None if cfg.standard_cpu_mode else 4.0
    available_ram = hw.get("available_cpu_ram_gb")
    if required_ram is not None and (available_ram is None or float(available_ram) < required_ram):
        result["compatible"] = False
        hw["can_load"] = False
        hw["minimum_available_ram_gib_for_verification"] = required_ram
        hw["reason"] = (f"local VLM operation requires at least {required_ram:.2f} GiB available system RAM; "
                        + ("measurement unavailable" if available_ram is None else f"{float(available_ram):.2f} GiB is available"))
    if hw.get("selected_device") == "cuda":
        free_vram = hw.get("current_free_vram_gb")
        if free_vram is None or float(free_vram) < 2.0:
            result["compatible"] = False
            hw["can_load"] = False
            hw["minimum_free_vram_gib_for_verification"] = 2.0
            hw["reason"] = ("CUDA VLM operation requires at least 2.00 GiB free VRAM; "
                            + ("measurement unavailable" if free_vram is None else f"{float(free_vram):.2f} GiB is free"))
    result["compatibility_status"] = "compatible" if result["compatible"] else "incompatible"
    result["reason"] = hw.get("reason", "")
    if generator_key:
        try:
            gen_spec = cfg.spec(generator_key)
            if checkpoint_record(gen_spec)["model_id"].casefold() == spec.model_id.casefold() and \
                    str(checkpoint_record(gen_spec)["revision"]).casefold() == str(checkpoint_record(spec)["revision"]).casefold():
                result["compatible"] = False
                result["compatibility_status"] = "same checkpoint as generation model"
                result["reason"] = "Aliases and quantizations do not make the generation checkpoint a separate verifier."
            elif gen_spec.family == spec.family:
                result["family_warning"] = "Distinct checkpoint, same model family; family-level independence is not claimed."
        except KeyError:
            result["compatible"] = False
            result["compatibility_status"] = "generation model identity unavailable"
    return result


def _package_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _expected_hf_snapshot_path(spec: ModelSpec, cache_dir: Optional[str]) -> Optional[str]:
    local = _local_hf_snapshot_path(spec.model_id, spec.revision, cache_dir)
    if local is not None:
        return str(local)
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
        root = Path(cache_dir).expanduser() if cache_dir else Path(HF_HUB_CACHE)
        revision = spec.revision or "main"
        return str(root / ("models--" + spec.model_id.replace("/", "--")) / "snapshots" / revision)
    except Exception:
        return None


def _enrich_model_readiness(key: str, cfg: RegistryConfig, result: Dict[str, Any]) -> Dict[str, Any]:
    """Attach stable, UI-friendly readiness fields without hiding raw evidence."""
    spec = _standard_cpu_spec(cfg, key)
    quantization = (spec.options.get("quantization") if "quantization" in spec.options
                    else cfg.default_quantization)
    if spec.kind in {"hf_local", "blip"}:
        required = ["huggingface_hub", "torch", "transformers", "Pillow"]
        if quantization:
            required.extend(["bitsandbytes", "accelerate"])
        packages = {name: _package_available("PIL" if name == "Pillow" else name)
                    for name in dict.fromkeys(required)}
        result["required_runtime_packages"] = list(packages)
        result["runtime_package_availability"] = packages
        result["expected_local_model_identifier"] = spec.model_id
        result["expected_local_checkpoint_path"] = _expected_hf_snapshot_path(
            spec, spec.options.get("cache_dir"))
        result["resolved_local_checkpoint_path"] = (result.get("local_snapshot")
                                                     if result.get("installed") else None)
        result["verification_adapter_id"] = ("hf-local-structured-image-claim-v1"
                                              if spec.kind == "hf_local" and spec.verification_supported else None)
        if not spec.supports_image_input:
            adapter_state = "Unsupported image input"
        elif not spec.verification_supported or spec.kind != "hf_local":
            adapter_state = "Adapter unavailable"
        elif not result.get("installed"):
            adapter_state = "Registered; local config compatibility not checked"
        elif result.get("adapter_compatibility"):
            adapter_state = "Compatible" if " maps local config " in result["adapter_compatibility"] else "Compatibility error"
        else:
            adapter_state = "Compatibility error"
        result["verification_adapter_status"] = adapter_state
    elif spec.kind == "llama_cpp":
        result["required_runtime_packages"] = ["configured llama-server executable"]
        result["runtime_package_availability"] = {
            "llama-server.exe": bool(result.get("executable_path") and Path(result["executable_path"]).is_file())}
        result["expected_local_model_identifier"] = spec.model_id
        result["expected_local_checkpoint_path"] = result.get("local_model_path")
        result["resolved_local_checkpoint_path"] = result.get("local_model_path") if result.get("installed") else None
        result["verification_adapter_id"] = "llama.cpp-local-target-inspection-v1" if spec.verification_supported else None
        result["verification_adapter_status"] = "Registered for self-verification" if spec.verification_supported else "Adapter unavailable"
    else:
        result["required_runtime_packages"] = []
        result["runtime_package_availability"] = {}
        result["verification_adapter_id"] = None
        result["verification_adapter_status"] = "Adapter unavailable"

    installation = str(result.get("installation_status", "unknown")).lower()
    if result.get("installed"):
        result["local_installation_status"] = "Installed"
    elif "incomplete" in installation:
        result["local_installation_status"] = "Incomplete"
    elif "unknown" in installation or "unresolved" in installation:
        result["local_installation_status"] = "Unresolved"
    else:
        result["local_installation_status"] = "Missing"

    packages = result.get("runtime_package_availability", {})
    missing_packages = [name for name, available in packages.items() if not available]
    result["missing_runtime_packages"] = missing_packages
    result["backend_name"] = result.get("supported_backend", spec.kind)
    result["image_input_status"] = "Supported" if spec.supports_image_input else "Unsupported"
    result["resource_requirements"] = result.get("resource_requirements") or {}
    reason = str(result.get("reason", "") or "")
    lower_reason = reason.casefold()
    hardware = result["resource_requirements"]
    if spec.kind in {"hf_local", "blip"}:
        hardware.setdefault("minimum_available_ram_gib_for_verification",
                            None if cfg.standard_cpu_mode else 4.0)
        if cfg.standard_cpu_mode:
            hardware["windows_ram_reserve_gib_informational"] = 3.0
            hardware["reserve_is_admission_gate"] = False
            hardware["memory_estimates_are_admission_gates"] = False
        else:
            hardware.setdefault("minimum_free_vram_gib_for_verification", 2.0)
    elif spec.kind == "llama_cpp":
        hardware.setdefault("minimum_available_ram_gib", DEFAULT_MINIMUM_RAM_GIB)
        hardware.setdefault("minimum_windows_ram_reserve_gib", 3.0)
    resource_status = str(hardware.get("status", "")).casefold()
    available_ram = hardware.get("available_cpu_ram_gb")
    free_vram = hardware.get("current_free_vram_gb")
    if spec.kind == "llama_cpp":
        snapshot = hardware.get("current_snapshot", {})
        available_ram = snapshot.get("host_ram_available_gib", available_ram)
        free_vram = snapshot.get("gpu_vram_free_gib", free_vram)

    cpu_gguf = bool(cfg.standard_cpu_mode and spec.kind == "llama_cpp"
                    and spec.options.get("profile_key") == "qwen2.5-vl-3b-cpu")
    if cpu_gguf:
        admission = hardware.get("admission") or {}
        admission_blockers = [str(item).lower() for item in admission.get("blockers", [])]
        telemetry_missing = any(any(marker in blocker for marker in (
            "telemetry is missing", "telemetry is invalid", "timestamp is missing",
            "timestamp is invalid", "telemetry is stale",
            "available host ram measurement is missing or invalid")) for blocker in admission_blockers)
        ram_below_floor = any("below the standard cpu prelaunch floor" in blocker
                              for blocker in admission_blockers)
        critical_pressure = any("pressure is critical" in blocker for blocker in admission_blockers)
        if not result.get("installed"):
            hardware_state = "CPU GGUF assets or executable not verified"
        elif not result.get("compatible"):
            hardware_state = ("Memory telemetry unavailable" if telemetry_missing else
                              "Insufficient RAM" if ram_below_floor else
                              "Critical memory pressure" if critical_pressure else "CPU resources blocked")
        elif result.get("server_runtime_status") == "Unknown listener refused":
            hardware_state = result["server_runtime_status"]
        elif not result.get("server_running"):
            hardware_state = "CPU server not started"
        elif result.get("server_runtime_ready") is not True:
            hardware_state = result.get("server_runtime_status") or "CPU endpoint health or alias not verified"
        else:
            hardware_state = "Ready"
    elif not spec.supports_image_input:
        hardware_state = "Unknown"
    elif missing_packages:
        hardware_state = "Missing dependency"
    elif result.get("installed") and spec.verification_supported and spec.kind == "hf_local" and not result.get("adapter_compatibility"):
        hardware_state = "Compatibility error"
    elif not cfg.standard_cpu_mode and "insufficient_host_ram" in resource_status:
        hardware_state = "Insufficient RAM"
    elif "insufficient_vram" in resource_status or "vram_measurement_unavailable" in resource_status:
        hardware_state = "Insufficient VRAM"
    elif (not cfg.standard_cpu_mode and
          (available_ram is None or type(available_ram) not in (int, float)
           or not math.isfinite(float(available_ram))
           or float(available_ram) < float(hardware.get("minimum_available_ram_gib",
                                                         hardware.get("minimum_available_ram_gib_for_verification", 4.0))))):
        hardware_state = "Insufficient RAM"
    elif (not cfg.standard_cpu_mode and (free_vram is None or type(free_vram) not in (int, float)
          or not math.isfinite(float(free_vram)) or float(free_vram) < 2.0)):
        hardware_state = "Insufficient VRAM"
    elif spec.kind == "llama_cpp" and hardware.get("current_snapshot", {}).get("gpu_available") is not True:
        hardware_state = "CUDA unavailable or unknown"
    elif spec.kind == "llama_cpp" and (result.get("model_integrity_status") != "Verified"
                                        or result.get("projector_integrity_status") != "Verified"):
        hardware_state = "Invalid model/projector" if "Invalid model/projector" in {
            result.get("model_integrity_status"), result.get("projector_integrity_status")} else "Unknown model/projector identity"
    elif spec.kind == "llama_cpp" and not result.get("server_runtime_ready"):
        hardware_state = result.get("server_runtime_status") or "Unknown"
    elif any(token in lower_reason for token in ("cuda was explicitly requested", "cuda is unavailable", "backend unavailable", "server must be started")):
        hardware_state = "Backend unavailable"
    elif not cfg.standard_cpu_mode and any(token in lower_reason for token in ("host ram", "system ram", "available system ram", "insufficient_host_ram")):
        hardware_state = "Insufficient RAM"
    elif any(token in lower_reason for token in ("vram", "gpu memory", "insufficient_vram")):
        hardware_state = "Insufficient VRAM"
    elif not result.get("resource_requirements"):
        hardware_state = "Unknown"
    elif result.get("compatible"):
        hardware_state = "Ready"
    elif not result.get("installed") or not spec.verification_supported:
        hardware_state = "Unknown"
    else:
        hardware_state = "Compatibility error"
    if missing_packages:
        reason = "Missing required local package(s): " + ", ".join(missing_packages)
    elif hardware_state == "Insufficient RAM" and not reason:
        required_ram = float(hardware.get("minimum_available_ram_gib",
                                          hardware.get("minimum_available_ram_gib_for_verification", 4.0)))
        reason = (f"At least {required_ram:.1f} GiB available system RAM is required; "
                  "complete model-load estimates may require more.")
    elif hardware_state == "Insufficient VRAM" and not reason:
        reason = "At least 2 GiB free VRAM is required."

    adapter_ok = (spec.verification_supported and spec.supports_image_input and
                  spec.kind in {"hf_local", "llama_cpp"} and
                  result.get("verification_adapter_status") not in {"Adapter unavailable", "Unsupported image input", "Compatibility error"})
    backend_ok = spec.kind != "llama_cpp" or bool(result.get("server_running"))
    deps_ok = not missing_packages
    result["hardware_readiness"] = hardware_state
    result["readiness_status"] = ("Ready" if result.get("installed") and result.get("compatible") and adapter_ok and deps_ok and backend_ok
                                  else result["verification_adapter_status"] if result["verification_adapter_status"] in {"Adapter unavailable", "Unsupported image input", "Compatibility error"}
                                  else "Not installed" if result["local_installation_status"] == "Missing"
                                  else "Unknown" if result["local_installation_status"] in {"Unresolved", "Incomplete"}
                                  else hardware_state)
    result["readiness_reason"] = reason or result.get("reason", "")
    result["runnable_for_generation"] = bool(
        spec.generation_supported and spec.supports_image_input and result.get("installed") and
        result.get("compatible") and deps_ok and backend_ok)
    result["selectable_for_verification"] = bool(
        spec.kind == "hf_local" and spec.verification_supported and spec.supports_image_input and
        result.get("installed") and result.get("compatible") and adapter_ok and deps_ok and backend_ok)
    if cpu_gguf:
        result["runnable_for_generation"] = bool(result.get("server_running") and
            result.get("server_runtime_ready") and result.get("compatible") and deps_ok)
        result["selectable_for_verification"] = bool(result["runnable_for_generation"] and spec.verification_supported)
        result["readiness_status"] = "Ready" if result["runnable_for_generation"] else hardware_state
        result["readiness_reason"] = ("Owned CPU-only process, healthy endpoint, expected alias, trusted assets and current RAM admission passed." if result["runnable_for_generation"]
                                      else result.get("reason", "CPU GGUF readiness is blocked."))
    result["availability"] = "Selectable" if result["selectable_for_verification"] else "Unavailable"
    return result


def registry_model_status(key: str, *, cfg: Optional[RegistryConfig] = None,
                          generator_key: Optional[str] = None,
                          resource_snapshot: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return install, adapter, dependency and resource states with explicit semantics."""
    cfg = cfg or RegistryConfig(mode="local")
    result = _registry_model_status_details(key, cfg=cfg, generator_key=generator_key,
                                            resource_snapshot=resource_snapshot)
    return _enrich_model_readiness(key, cfg, result)


def verification_registry_rows(*, cfg: Optional[RegistryConfig] = None,
                               generator_key: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return every registered image-capable model, including blocked candidates.

    The returned list is an inventory, not a promise that every row has an
    implemented verifier adapter.  In particular, GGUF models remain visible
    with their concrete backend/adapter blocker instead of disappearing from
    cross-model discovery.
    """
    cfg = cfg or RegistryConfig(mode="local")
    if cfg.standard_cpu_mode:
        for key, spec in CATALOG.items():
            if spec.kind in {"hf_local", "blip"}:
                cfg.models[key] = _standard_cpu_spec(cfg, key)
    image_models = [key for key, spec in CATALOG.items()
                    if spec.supports_image_input]
    rows = []
    generator_cpu_hw = None
    qwen_generator_sequential_release = False
    if (cfg.standard_cpu_mode and generator_key and generator_key in CATALOG
            and cfg.spec(generator_key).kind in {"hf_local", "blip"}):
        try:
            generator_cpu_model = make_vlm(_standard_cpu_spec(cfg, generator_key),
                                           default_quantization=None, strict_quantization=False)
            generator_cpu_hw = model_hardware_preflight(generator_cpu_model, cfg.memory_policy,
                                                        include_alternatives=False, standard_cpu_mode=True)
        except Exception:
            generator_cpu_hw = None
    elif (cfg.standard_cpu_mode and generator_key and generator_key in CATALOG
          and cfg.spec(generator_key).kind == "llama_cpp"
          and cfg.spec(generator_key).options.get("profile_key") == "qwen2.5-vl-3b-cpu"):
        try:
            from .standard_cpu_policy import load_cpu_gguf_profile
            # The exact Qwen generator is released before verifier admission;
            # no concurrent-model RAM estimate is an eligibility gate.
            qwen_generator_sequential_release = True
        except (OSError, ValueError, KeyError, TypeError):
            qwen_generator_sequential_release = False
    for key in image_models:
        try:
            row = registry_model_status(key, cfg=cfg, generator_key=generator_key)
            if (cfg.standard_cpu_mode and generator_cpu_hw and key != generator_key
                    and row.get("selectable_for_verification")):
                verifier_hw = row.get("resource_requirements") or {}
                generator_delta = generator_cpu_hw.get("estimated_complete_operation_system_ram_delta_gb")
                verifier_delta = verifier_hw.get("estimated_complete_operation_system_ram_delta_gb")
                available_values = [float(value) for value in
                                    (generator_cpu_hw.get("available_cpu_ram_gb"),
                                     verifier_hw.get("available_cpu_ram_gb"))
                                    if isinstance(value, (int, float)) and math.isfinite(float(value))]
                available = min(available_values) if available_values else None
                combined = (float(generator_delta) + float(verifier_delta)
                            if isinstance(generator_delta, (int, float))
                            and isinstance(verifier_delta, (int, float)) else None)
                required = None
                verifier_hw["combined_cross_model_operation_ram_delta_gib_informational"] = combined
                verifier_hw["combined_cross_model_required_available_ram_gib"] = None
                verifier_hw["cross_model_execution"] = "generator released before verifier load"
                row["cross_model_execution"] = "sequential_generator_release_then_verifier"
            elif (cfg.standard_cpu_mode and qwen_generator_sequential_release
                  and row.get("selectable_for_verification")):
                verifier_hw = row.get("resource_requirements") or {}
                verifier_delta = verifier_hw.get("estimated_complete_operation_system_ram_delta_gb")
                combined = (float(verifier_delta) if isinstance(verifier_delta, (int, float))
                            and math.isfinite(float(verifier_delta)) else None)
                verifier_hw["combined_cross_model_operation_ram_delta_gib_informational"] = combined
                verifier_hw["combined_cross_model_required_available_ram_gib"] = None
                verifier_hw["cross_model_memory_basis"] = (
                    "generator is released after generation and selection; current RAM estimates are informational")
                verifier_hw["cross_model_execution"] = "generator released before verifier load"
                row["cross_model_execution"] = "sequential_generator_release_then_verifier"
        except Exception as exc:  # retain a per-model diagnostic; do not turn the entire table into an empty result
            spec = cfg.spec(key)
            row = {**checkpoint_record(spec), "display_name": spec.display_name or key,
                   "supports_image_input": spec.supports_image_input,
                   "supported_for_verification": spec.verification_supported,
                   "supported_backend": spec.kind,
                   "installed": False, "compatible": False,
                   "installation_status": "unknown", "local_installation_status": "Unresolved",
                   "verification_adapter_status": "Unknown", "hardware_readiness": "Unknown",
                   "readiness_status": "Unknown", "availability": "Unavailable",
                   "selectable_for_verification": False,
                   "reason": f"Readiness check failed: {type(exc).__name__}: {str(exc)[:180]}"}
        if not CATALOG[key].verification_supported:
            row.update(compatible=False, compatibility_status="unsupported verifier path",
                       readiness_status="Adapter unavailable", availability="Unavailable",
                       selectable_for_verification=False,
                       verification_adapter_status="Adapter unavailable",
                       readiness_reason="No registered structured image-claim verification path; this model cannot be selected as a verifier.",
                       reason="No registered structured image-claim verification path; this model cannot be selected as a verifier.")
        rows.append(row)
    return rows


def _check_local_hf_adapter_path(model: HFLocalVLM) -> Tuple[bool, str]:
    """Check cached model config-to-adapter mapping without loading weights or using network."""
    available, reason = model.available()
    if not available:
        return False, reason
    try:
        _, auto_class, model_config = model._resolve_model_class()
    except Exception as exc:
        return False, (f"local model config is not supported by the configured Transformers adapter: "
                       f"{type(exc).__name__}: {str(exc)[:180]}")
    return True, f"{auto_class} maps local config model_type={getattr(model_config, 'model_type', 'unknown')}"


def model_hardware_preflight(model: VisionLanguageModel, policy: MemoryPolicy, *, include_alternatives: bool = True,
                             available_vram_gb: Optional[float] = None,
                             standard_cpu_mode: bool = False) -> Dict[str, Any]:
    """Preflight the actual streaming load path and estimate inference residency.

    Generator and verifier are admitted independently: the residency manager
    unloads one before loading the next, so their load peaks are not summed.
    """
    if standard_cpu_mode and getattr(model, "registry_key", "") == "gguf-qwen2.5-vl-3b-cpu":
        from .standard_cpu_policy import (estimate_cpu_gguf_working_set,
            evaluate_standard_cpu_resources, evaluate_standard_cpu_request_resources,
            load_cpu_gguf_profile)
        profile = load_cpu_gguf_profile()
        server = model.server
        snapshot = local_cpu_resource_snapshot()
        estimate = estimate_cpu_gguf_working_set(server.model, server.mmproj, profile)
        required = estimate["estimated_cpu_working_set_gib"]
        listener = _listener_process_info(server.port)
        owned = bool(server.process is not None and server.process.poll() is None
            and listener.get("pid") == (server.process_identity or {}).get("pid")
            and listener.get("process_create_time_epoch") == (server.process_identity or {}).get("process_create_time_epoch"))
        if owned:
            snapshot = local_cpu_resource_snapshot(listener.get("pid"))
            admission = evaluate_standard_cpu_request_resources(
                snapshot, server_process_rss_gib=snapshot.get("server_process_rss_gib"))
            readiness = server.cpu_endpoint_readiness(listener)
            if not readiness.get("ready"):
                admission = {**admission, "ready": False,
                    "blockers": [*admission.get("blockers", []), readiness.get("reason", "owned endpoint is not ready")]}
        else:
            admission = evaluate_standard_cpu_resources(snapshot)
        return {"model_id": model.model_id, "status": ("standard_cpu_owned_server_request_ready" if owned and admission["ready"] else
                "standard_cpu_preflight_passed_not_loaded" if admission["ready"] else "insufficient_host_ram_or_pressure"),
            "quantization": "Q4_K_M weights + Q8_0 projector", "estimated_vram_gb": None,
            "estimated_model_footprint_vram_gb": None, "estimated_inference_peak_vram_gb": None,
            "inference_peak_vram_source": "not applicable; explicit CPU-only GGUF profile",
            "estimated_complete_operation_system_ram_delta_gb": 0.0,
            "system_ram_estimate_source": "provisional informational estimate only; does not affect Standard CPU Qwen admission",
            "estimated_load_peak_ram_gb": estimate["estimated_cpu_working_set_gib"],
            "load_estimate_method": "actual Q4_K_M and Q8_0 file sizes plus provisional v2 runtime/context allowance; informational only",
            "current_free_vram_gb": None, "total_vram_gb": None, "usable_vram_gb": None,
            "configured_vram_reserve_gb": None, "selected_device": "cpu", "cpu_offload_active": False,
            "execution_strategy": "CPU-only llama.cpp; one local process and one in-flight request",
            "host_staging_estimate_gb": estimate["weights_gib"], "cpu_offloaded_weights_estimate_gb": 0.0,
            "total_system_ram_gb": snapshot["host_ram_total_gib"], "available_cpu_ram_gb": snapshot["host_ram_available_gib"],
            "process_rss_gb": snapshot["process_rss_gib"], "required_ram_reserve_gb": None,
            "windows_ram_reserve_gib_informational": 3.0,
            "peak_system_ram_requirement_gb": None,
            "resource_policy": "tavci-standard-cpu-sequential-v2", "can_load": bool(admission["ready"]),
            "reason": "; ".join(admission["blockers"]) if not admission["ready"] else "CPU-only model-load admission passed; runtime endpoint ownership and request-time RAM checks remain required",
            "admission": admission, "cpu_gguf_estimate": estimate, "alternatives": []}
    backend = None if standard_cpu_mode else default_backend()
    total, free = ((None, None) if backend is None else (gb(backend.total()), gb(backend.free())))
    if available_vram_gb is not None and total is not None:
        free = min(total, max(0.0, float(available_vram_gb)))
    rss, _ = process_ram_bytes()
    ram_total_bytes, ram_available_bytes = system_ram_bytes()
    if ram_available_bytes is None:
        _, ram_available_bytes = process_ram_bytes()
    ram_total, ram_available, process_rss = gb(ram_total_bytes), gb(ram_available_bytes), gb(rss)
    reserve = float(policy.vram_reserve_gb)
    configured_budget = policy.vram_budget_gb
    usable_vram = None
    if free is not None and total is not None:
        usable_vram = max(0.0, min(free, total - reserve,
                                   configured_budget if configured_budget is not None else total - reserve))
    estimate = model.estimate_vram_gb()
    quantization = getattr(model, "quantization", None)
    requested_device = getattr(model, "device", "cpu")
    cuda_available = backend.has_cuda() if backend is not None else False
    use_cuda = requested_device == "cuda" and cuda_available
    can_load, reason = True, "preflight passed; weights remain lazy until the first call"
    from .gpu_memory import params_from_id
    params_b = getattr(model, "params_b", None) or params_from_id(model.model_id) or 0.0
    streaming_stage_gb = estimate_streaming_load_peak_ram_gb(model.model_id)
    unknown_profile = streaming_stage_gb is None
    # Unknown architectures are charged as a full bf16 checkpoint staging peak;
    # known profiles use synchronous safetensors tensor-by-tensor streaming.
    staging_gb = ((float(params_b) * 2.3 if unknown_profile else streaming_stage_gb) if use_cuda else
                  (float(params_b) * 2.3 if standard_cpu_mode and params_b else (estimate or 0.0)))
    ram_reserve = float(policy.ram_reserve_gb)
    cpu_offload = bool(getattr(model, "cpu_offload", False))
    status = "preflight_passed_not_loaded"
    if requested_device == "cuda" and not cuda_available:
        can_load, reason = False, "CUDA was explicitly requested but is unavailable; CPU fallback is disabled for this model configuration"
        status = "cuda_unavailable"
    cpu_offloaded_weights_gb = 0.0
    # The SmolVLM figures below come from the preserved end-to-end RTX 4060
    # Laptop run (Transformers 5.22.1, bf16, no offload). For other local models,
    # the inference-phase system-RAM delta is a conservative borrowed floor,
    # not a measured model-specific profile.
    empirical_smol = "smolvlm-instruct" in model.model_id.lower()
    measured_load_system_delta_gb = 0.365 if empirical_smol else None
    inference_system_delta_gb = 0.855
    calibrated_smol_vram = 4.812 if empirical_smol and quantization is None and use_cuda else None
    inference_vram_requirement = max(estimate or 0.0, calibrated_smol_vram or 0.0) if calibrated_smol_vram else estimate
    if empirical_smol and not standard_cpu_mode:
        staging_gb = max(staging_gb, measured_load_system_delta_gb or 0.0)
    end_to_end_host_delta_gb = staging_gb + inference_system_delta_gb
    if quantization:
        try:
            import bitsandbytes  # noqa: F401
            import accelerate  # noqa: F401
        except Exception as exc:
            can_load, reason = False, f"{quantization} quantization requires working bitsandbytes and accelerate ({type(exc).__name__}: {exc})"
        supported = any(x in model.model_id.lower() for x in (
            "qwen2.5-vl", "qwen2-vl", "llava-1.5", "smolvlm", "idefics3"))
        if not supported:
            can_load, reason = False, f"{model.model_id} is not in the checked bitsandbytes compatibility set; select an explicitly supported architecture or disable quantization"
            status = "unsupported_quantization_architecture"
    if use_cuda and cpu_offload and estimate is not None:
        # CPU-dispatched quantized models can leave non-quantized modules at base
        # precision. Conservatively reserve for the FP16 portion that will not
        # fit in the usable GPU budget; Accelerate max_memory imposes this cap.
        full_precision_model_gb = float(params_b) * 2.3 if params_b else estimate
        cpu_offloaded_weights_gb = max(0.0, full_precision_model_gb - (usable_vram or 0.0))
    if requested_device == "cuda" and not cuda_available:
        # The caller asked for CUDA explicitly. Preserve that failure instead
        # of treating CPU as a fallback device for this request.
        pass
    elif use_cuda:
        if usable_vram is None:
            can_load, reason = False, "CUDA free VRAM could not be measured; refusing to start without a safe preflight"
            status = "vram_measurement_unavailable"
        elif inference_vram_requirement is not None and inference_vram_requirement > usable_vram and not cpu_offload:
            can_load, reason = False, (f"estimated complete inference peak {inference_vram_requirement:.2f} GB exceeds currently usable VRAM {usable_vram:.2f} GB "
                                       f"after preserving the configured {reserve:.2f} GB reserve")
            status = "insufficient_vram"
        elif unknown_profile and quantization:
            can_load, reason = False, (f"no verified streaming-load profile is available for {model.model_id}; refusing to use a whole-model "
                                       "host-RAM guess for a quantized load")
            status = "load_peak_unknown"
        elif ram_available is None or ram_available < end_to_end_host_delta_gb + ram_reserve + cpu_offloaded_weights_gb:
            ram_text = "unavailable" if ram_available is None else f"{ram_available:.2f} GB"
            can_load, reason = False, (f"complete inference needs an estimated {end_to_end_host_delta_gb:.2f} GB host RAM for model staging plus inference"
                                       + (f" plus {cpu_offloaded_weights_gb:.2f} GB CPU-offloaded weights" if cpu_offloaded_weights_gb else "")
                                       + f" and the {ram_reserve:.2f} GB Windows/app RAM reserve; {ram_text} is available")
            status = "insufficient_host_ram"
        elif cpu_offload and ram_available < staging_gb + cpu_offloaded_weights_gb + ram_reserve:
            can_load, reason = False, (f"CPU offload is enabled but {ram_available:.2f} GB RAM is available; "
                                       f"{staging_gb + cpu_offloaded_weights_gb:.2f} GB estimated working weights plus "
                                       f"{ram_reserve:.2f} GB reserve is required")
            status = "insufficient_host_ram"
    else:
        if quantization:
            can_load, reason = False, "requested bitsandbytes GPU quantization cannot run on CPU; choose a small CPU model or enable a compatible CUDA device"
            status = "quantization_requires_cuda"
        elif standard_cpu_mode:
            # Standard CPU estimates are diagnostic only; actual load/request
            # failures are handled by the backend and reported without a fixed floor.
            can_load, reason = True, "CPU adapter and local installation are compatible; RAM estimates are informational"
        elif ram_available is None or (estimate is None and staging_gb <= 0) or ram_available < end_to_end_host_delta_gb + ram_reserve:
            can_load, reason = False, (f"CPU complete-operation estimate {end_to_end_host_delta_gb:.2f} GB plus "
                                       f"{ram_reserve:.2f} GiB Standard RAM floor exceeds available RAM {ram_available}")
            status = "insufficient_host_ram"
    if not can_load and status == "preflight_passed_not_loaded":
        status = "model_configuration_incompatible"
    if not can_load and "bitsandbytes" in reason.lower():
        status = "missing_quantization_dependency"
    stage_for_decision = end_to_end_host_delta_gb + cpu_offloaded_weights_gb
    alternatives: List[Dict[str, Any]] = []
    if include_alternatives:
        alternatives_by_model = ([("qwen2.5-vl-3b", "smaller Qwen2.5-VL generator"), ("smolvlm", "small VLM; model-free verification unless another family is selected")]
                                 if "7b" in model.model_id.lower() else [("smolvlm", "small VLM fallback")])
        for alt_key, label in alternatives_by_model:
            if alt_key not in CATALOG or alt_key == getattr(model, "model_id", None):
                continue
            try:
                alt = make_vlm(CATALOG[alt_key], default_quantization="4bit")
                alt_hw = model_hardware_preflight(alt, policy, include_alternatives=False,
                                                   standard_cpu_mode=standard_cpu_mode)
                alternatives.append({"key": alt_key, "label": label, "can_load": alt_hw["can_load"],
                                     "status": alt_hw["status"], "quantization": alt_hw["quantization"],
                                     "estimated_inference_peak_vram_gb": alt_hw["estimated_inference_peak_vram_gb"],
                                     "estimated_load_peak_ram_gb": alt_hw["estimated_load_peak_ram_gb"],
                                     "reason": alt_hw["reason"]})
            except Exception as exc:  # noqa: BLE001
                alternatives.append({"key": alt_key, "label": label, "can_load": False, "reason": str(exc)})
    inference_vram_estimate = inference_vram_requirement
    empirical_smol_profile_matches = bool(empirical_smol and quantization is None and use_cuda and total is not None and 7.5 <= total <= 9.0)
    return {"model_id": model.model_id, "status": status, "quantization": quantization or "none", "estimated_vram_gb": estimate,
            "estimated_model_footprint_vram_gb": estimate,
            "estimated_inference_peak_vram_gb": inference_vram_estimate,
            "inference_peak_vram_source": "measured SmolVLM end-to-end peak (model + resident CLIP)" if calibrated_smol_vram else "analytical/model estimate; not measured for this model",
            "estimated_inference_peak_ram_gb": round((process_rss or 0.0) + (1.768 - 0.657 if empirical_smol else inference_system_delta_gb) + cpu_offloaded_weights_gb, 3),
            "estimated_complete_operation_system_ram_delta_gb": round(end_to_end_host_delta_gb + cpu_offloaded_weights_gb, 3),
            "system_ram_estimate_source": ("parameter-count CPU weight working-set estimate plus 0.855 GiB activation headroom; not measured on CPU"
                                            if standard_cpu_mode else
                                            "measured SmolVLM load delta 0.365 GiB + inference-phase delta 0.855 GiB"
                                            if empirical_smol else
                                            "model-specific streaming-load estimate + 0.855 GiB borrowed inference-phase floor; unvalidated for this model"),
            "measured_smol_profile_hardware_match": empirical_smol_profile_matches,
            "estimated_load_peak_ram_gb": round(staging_gb + cpu_offloaded_weights_gb, 3),
            "load_estimate_method": ("largest model-config tensor x1.5 + 0.08 GiB floor; Transformers safetensors/meta/synchronous path"
                                     if not unknown_profile else "conservative full-model host staging; no verified streaming profile"),
            "current_free_vram_gb": free, "total_vram_gb": total, "usable_vram_gb": usable_vram,
            "configured_vram_reserve_gb": reserve,
            "selected_device": "cuda" if requested_device == "cuda" else "cpu",
            "cpu_offload_active": cpu_offload, "execution_strategy": "sequential generator/verifier; at most one large local model resident",
            "host_staging_estimate_gb": round(staging_gb, 3), "cpu_offloaded_weights_estimate_gb": round(cpu_offloaded_weights_gb, 3),
            "total_system_ram_gb": ram_total, "available_cpu_ram_gb": ram_available, "process_rss_gb": process_rss,
            "required_ram_reserve_gb": (None if standard_cpu_mode else ram_reserve),
            "windows_ram_reserve_gib_informational": (3.0 if standard_cpu_mode else None),
            "peak_system_ram_requirement_gb": (None if standard_cpu_mode else round(stage_for_decision + ram_reserve, 3)),
            "memory_estimate_is_admission_gate": not standard_cpu_mode,
            "resource_policy": "tavci-standard-cpu-sequential-v2" if standard_cpu_mode else "model-default",
            "can_load": bool(can_load), "reason": reason,
            "alternatives": alternatives}


def aggregate_preflight_hardware(hardware_roles: List[Dict[str, Any]], ram_reserve_gb: float) -> Dict[str, Any]:
    """Summarize sequential role memory using each role's complete-operation estimate."""
    if not hardware_roles:
        return {}
    load_peaks = [float(h.get("estimated_load_peak_ram_gb") or 0.0) for h in hardware_roles]
    operation_deltas = [float(h.get("estimated_complete_operation_system_ram_delta_gb")
                               if h.get("estimated_complete_operation_system_ram_delta_gb") is not None
                               else h.get("estimated_load_peak_ram_gb") or 0.0) for h in hardware_roles]
    return {"total_system_ram_gb": hardware_roles[0].get("total_system_ram_gb"),
            "available_system_ram_gb_at_preflight_gb": hardware_roles[0].get("available_cpu_ram_gb"),
            "process_rss_gb_at_preflight": hardware_roles[0].get("process_rss_gb"),
            "configured_ram_reserve_gb": float(ram_reserve_gb),
            "model_load_strategy": "sequential; largest per-model checkpoint-tensor working set",
            "models_loaded_simultaneously": False,
            "estimated_peak_model_load_working_set_gb": round(max(load_peaks, default=0.0), 3),
            "estimated_peak_complete_operation_ram_delta_gb": round(max(operation_deltas, default=0.0), 3),
            "estimated_peak_host_requirement_including_reserve_gb": round(max(operation_deltas, default=0.0) + ram_reserve_gb, 3),
            "simultaneous_generator_verifier_staging_summed": False}


def build_toolbox(cfg: Optional[RegistryConfig] = None, usage: Optional[UsageTracker] = None) -> Tuple[Optional[Toolbox], ToolboxReport]:
    """Construct the toolbox for ``cfg.mode``. Returns ``(None, report)`` if no generator can be configured.

    Construction never loads weights or contacts a network. ``report`` lists, per role, whether the model is ready and what
    the user must do (set a key, install a package, ...). Optional roles that are not ready are simply left out and noted.
    """
    cfg = cfg or config_from_env()
    if cfg.standard_cpu_mode:
        for key, spec in CATALOG.items():
            if spec.kind in {"hf_local", "blip"}:
                cfg.models[key] = _standard_cpu_spec(cfg, key)
            elif spec.kind == "llama_cpp" and spec.options.get("profile_key") == "qwen2.5-vl-3b-cpu":
                cfg.models[key] = _standard_cpu_spec(cfg, key)
            elif spec.kind in {"zero_shot_detector", "clip"}:
                cfg.models[key] = replace(spec, options={**spec.options, "device": "cpu",
                                                         "local_files_only": True})
    rep = ToolboxReport(cfg.mode)
    def fail(stage: str, category: str, model_id: Optional[str], explanation: str,
             corrective_action: str) -> None:
        rep.failure = {"stage": stage, "error_category": category,
                       "model_id": str(model_id or ""),
                       "explanation": str(explanation),
                       "corrective_action": str(corrective_action)}

    roles = default_roles(cfg.mode, cfg)
    generator_key = roles.get("generator") or roles.get("light")
    try:
        generator_spec = cfg.spec(generator_key) if generator_key else None
    except KeyError as exc:
        rep.messages.append(str(exc))
        rep.roles.append(RoleStatus("generator", str(generator_key or ""), "?", False, str(exc),
                                    needs_user_action="fix the model name", status="model_not_configured"))
        fail("configuration_validation", "unknown_generator_model", generator_key, rep.messages[-1],
             "Choose a model identifier from the supported model registry.")
        return None, rep
    if generator_spec and generator_spec.kind == "llama_cpp":
        selected_profile = GGUF_PROFILES.get(generator_spec.options.get("profile_key"))
        if selected_profile is not None and selected_profile.execution_mode == "cpu" and not cfg.standard_cpu_mode:
            rep.messages.append("The Qwen3B CPU-only GGUF profile is restricted to Standard non-research execution.")
            fail("configuration_validation", "cpu_profile_wrong_mode", generator_key, rep.messages[-1],
                 "Select the versioned CUDA-attested Qwen profile for research, or select Standard mode for the isolated CPU profile.")
            return None, rep
    if cfg.standard_cpu_mode and generator_spec and generator_spec.kind == "llama_cpp":
        selected = generator_spec
        if selected.options.get("profile_key") != "qwen2.5-vl-3b-cpu":
            rep.messages.append("Standard CPU permits only the versioned Qwen3B CPU-only GGUF profile; CUDA profiles remain isolated.")
            fail("configuration_validation", "cpu_backend_unavailable", generator_key, rep.messages[-1],
                 "Select the registered Qwen2.5-VL-3B CPU profile. Do not attach to a GPU/research endpoint.")
            return None, rep
        status = registry_model_status(generator_key, cfg=cfg, resource_snapshot=local_cpu_resource_snapshot())
        if not status.get("runnable_for_generation"):
            rep.messages.append(str(status.get("readiness_reason") or status.get("reason") or "CPU GGUF runtime is not ready"))
            fail("cpu_runtime_readiness", "cpu_gguf_not_ready", generator_key, rep.messages[-1],
                 "Start the exact application-owned Standard CPU server and satisfy its live endpoint, identity and RAM checks before Analyse.")
            return None, rep
    strategy = cfg.verification_strategy
    if strategy not in (None, "self", "cross_model", "disabled"):
        rep.messages.append("verification strategy must be self, cross_model, or disabled")
        fail("configuration_validation", "invalid_verification_strategy", None,
             rep.messages[-1], "Choose self, cross_model, or disabled.")
        return None, rep
    if strategy == "self":
        roles.pop("verifier", None)
        generator_key = roles.get("generator") or roles.get("light")
        try:
            if not cfg.spec(generator_key).verification_supported:
                raise ValueError("the generation model has no registered structured image-claim verification path")
        except (KeyError, ValueError) as exc:
            rep.messages.append(f"invalid self-verification configuration: {exc}")
            fail("configuration_validation", "invalid_self_verification", roles.get("generator"),
                 rep.messages[-1], "Choose a registered generator with a structured image-claim verification path.")
            return None, rep
    elif strategy == "cross_model":
        verifier_key = cfg.verifier_model_id
        if not verifier_key:
            rep.messages.append("cross_model verification requires an explicitly selected verifier model")
            fail("verifier_resolution", "verifier_not_selected", None,
                 rep.messages[-1], "Select an installed and compatible verifier explicitly; no fallback is performed.")
            return None, rep
        generator_key = roles.get("generator") or roles.get("light")
        try:
            validate_model_pair("cross_model", cfg.spec(generator_key), cfg.spec(verifier_key))
        except (KeyError, ValueError) as exc:
            rep.messages.append(f"invalid cross-model verification configuration: {exc}")
            fail("configuration_validation", "invalid_model_pair", verifier_key, rep.messages[-1],
                 "Select a different registered checkpoint with image input and a supported verification adapter.")
            return None, rep
        if not cfg.spec(verifier_key).verification_supported or cfg.spec(verifier_key).kind not in {"hf_local"}:
            rep.messages.append("the selected model has no enabled, implemented local image-claim verification backend")
            fail("verifier_resolution", "unsupported_verifier_backend", verifier_key, rep.messages[-1],
                 "Choose a model with a registered local image-claim verification adapter.")
            return None, rep
        installed, install_state, install_detail = _cached_hf_snapshot(cfg.spec(verifier_key),
            cfg.spec(verifier_key).options.get("cache_dir"))
        if not installed:
            rep.messages.append(f"selected verifier is not installed as a complete local image model ({install_state}): "
                                f"{install_detail or 'local files are missing'}; no download was attempted")
            fail("verifier_installation", "verifier_not_installed", verifier_key, rep.messages[-1],
                 "Use the existing approved local installation workflow, then refresh model status. No download was attempted.")
            return None, rep
        verifier_spec = cfg.spec(verifier_key)
        resolved_revision = _resolved_snapshot_revision(install_detail)
        cfg.models[verifier_key] = replace(verifier_spec,
            revision=verifier_spec.revision or resolved_revision,
            options={**verifier_spec.options, "local_files_only": True,
            "device": verifier_spec.options.get("device") or ("cpu" if cfg.standard_cpu_mode else "cuda"),
            "resolved_snapshot_revision": resolved_revision,
            "quantization": verifier_spec.options.get("quantization", cfg.default_quantization),
            "vram_reserve_gb": cfg.memory_policy.vram_reserve_gb,
            "cpu_ram_reserve_gb": cfg.memory_policy.ram_reserve_gb})
        roles["verifier"] = verifier_key
    elif strategy == "disabled":
        roles.pop("verifier", None)
    built: Dict[str, Any] = {}
    for role, key in roles.items():
        if not key:
            continue
        hardware: Dict[str, Any] = {}
        try:
            spec = cfg.spec(key)
        except KeyError as e:
            rep.roles.append(RoleStatus(role, key, "?", False, str(e), needs_user_action="fix the model name",
                                        status="model_not_configured"))
            continue
        try:
            if role in ("generator", "verifier", "light"):
                m = make_vlm(spec, cfg.default_quantization, cfg.strict_quantization)
                ok, why = m.available()
                if (strategy in {"self", "cross_model"} and role in {"generator", "verifier"}
                        and isinstance(m, HFLocalVLM)):
                    adapter_ok, adapter_reason = _check_local_hf_adapter_path(m)
                    if not adapter_ok:
                        ok, why = False, adapter_reason
                sequential_credit = None
                if role == "verifier" and strategy == "cross_model" and cfg.sequential_model_loading and not cfg.standard_cpu_mode:
                    try:
                        sequential_credit = _owned_generator_release_vram_credit(
                            cfg.spec(roles.get("generator") or roles.get("light")))
                    except KeyError:
                        sequential_credit = None
                hardware = (model_hardware_preflight(m, cfg.memory_policy,
                    available_vram_gb=(sequential_credit or {}).get("available_vram_gib_after_owned_generator_release"),
                    standard_cpu_mode=cfg.standard_cpu_mode)
                    if isinstance(m, HFLocalVLM) else {})
                if sequential_credit and hardware:
                    hardware["sequential_release_estimate"] = sequential_credit
                if hardware and strategy in {"self", "cross_model"} and not cfg.standard_cpu_mode:
                    available_ram = hardware.get("available_cpu_ram_gb")
                    minimum_ram = 4.0
                    if available_ram is None or float(available_ram) < minimum_ram:
                        hardware.update(can_load=False, status="insufficient_host_ram",
                            reason=(f"local VLM operation requires at least {minimum_ram:.2f} GiB available system RAM; "
                                    + ("measurement unavailable" if available_ram is None else f"{float(available_ram):.2f} GiB is available")))
                    elif not cfg.standard_cpu_mode and hardware.get("selected_device") == "cuda":
                        free_vram = hardware.get("current_free_vram_gb")
                        if free_vram is None or float(free_vram) < 2.0:
                            hardware.update(can_load=False, status="insufficient_vram",
                                reason=("CUDA VLM operation requires at least 2.00 GiB free VRAM; "
                                        + ("measurement unavailable" if free_vram is None else f"{float(free_vram):.2f} GiB is free")))
                if not hardware.get("can_load", True):
                    ok, why = False, hardware["reason"]
                if ok:
                    built[role] = m
            elif role == "grounder":
                m = make_grounder(spec)
                ok, why = m.available()
                built[role] = m
            elif role == "clip":
                from .reliability_analyzer import ClipScorer
                clip_options = {k: v for k, v in spec.options.items()
                               if k in ("device", "cache_dir", "local_files_only", "revision")}
                clip_options.setdefault("local_files_only", True)
                m, ok, why = ClipScorer(spec.model_id, **clip_options), True, ""
                built[role] = m
            elif role == "ocr":
                from .specialists import PaddleOCREngine
                m = PaddleOCREngine(**{k: v for k, v in spec.options.items()
                                       if k in ("lang", "local_model_dirs", "local_files_only")})
                ok, why = m.available()
                built[role] = m
            else:
                continue
        except Exception as e:  # noqa: BLE001
            rep.roles.append(RoleStatus(role, key, spec.kind, False, f"could not construct: {e}", status="model_configuration_error"))
            continue
        action = ""
        if not ok:
            action = ("export the API key named in the reason" if spec.remote else
                      "free system RAM or VRAM, reduce competing applications, or choose a smaller compatible model" if hardware else
                      "install the missing package(s) named in the reason" if "pip" in why or "needs" in why else "")
        role_state = (hardware.get("status", "preflight_passed_not_loaded") if hardware else
                      "configured_and_available" if ok else "configured_but_unavailable")
        rep.roles.append(RoleStatus(role, key, spec.kind, ok, why or "ready (weights load on first use)", spec.remote, action,
                                    hardware if role in ("generator", "verifier", "light") and isinstance(m, HFLocalVLM) else {},
                                    role_state))
    if cfg.standard_cpu_mode and strategy == "cross_model":
        generation_role = next((row for row in rep.roles if row.role in {"generator", "light"}), None)
        verifier_role = next((row for row in rep.roles if row.role == "verifier"), None)
        if generation_role and verifier_role and generation_role.ready and verifier_role.ready:
            verifier_role.hardware["cross_model_execution"] = "sequential_generator_release_then_verifier"
            verifier_role.hardware["memory_estimates_are_admission_gates"] = False
            verifier_role.hardware["windows_ram_reserve_gib_informational"] = 3.0
            verifier_role.hardware["combined_cross_model_required_available_ram_gib"] = None
            verifier_role.hardware["cross_model_memory_basis"] = (
                "generation and candidate selection complete before generator release; verifier is loaded only after confirmed release")
    gen = built.get("generator") or built.get("light")
    if gen is None:
        generator_row = next((r for r in rep.roles if r.role == "generator"), None)
        configured = roles.get("generator") or roles.get("light")
        if generator_row is not None and configured:
            rep.messages.append(f"Generator '{generator_row.model}' is configured but unavailable ({generator_row.status}): {generator_row.reason}")
            fail("generator_initialization", generator_row.status or "generator_unavailable", configured,
                 generator_row.reason or rep.messages[-1],
                 generator_row.needs_user_action or "Resolve the generation model's installation, runtime, identity and resource blockers.")
            compatible = [a for a in generator_row.hardware.get("alternatives", []) if a.get("can_load")]
            if compatible:
                rep.messages.append("Preflight-compatible alternatives: " + "; ".join(
                    f"{a['key']} ({a['label']}, estimated load working set {a.get('estimated_load_peak_ram_gb')} GB)"
                    for a in compatible))
        else:
            rep.messages.append(f"mode '{cfg.mode}': no generator model is configured. Check the local model configuration.")
            fail("generator_resolution", "generator_not_configured", None, rep.messages[-1],
                 "Select a registered generation model in the local model configuration.")
        all_local_hw = [r.hardware for r in rep.roles if r.hardware]
        if all_local_hw:
            rep.hardware = aggregate_preflight_hardware(all_local_hw, cfg.memory_policy.ram_reserve_gb)
        return None, rep
    if strategy == "cross_model" and built.get("verifier") is None:
        rep.messages.append("selected cross-model verifier is unavailable or failed hardware preflight; execution is disabled")
        verifier_row = next((row for row in rep.roles if row.role == "verifier"), None)
        fail("verifier_initialization", (verifier_row.status if verifier_row else "verifier_unavailable"),
             roles.get("verifier"), verifier_row.reason if verifier_row else rep.messages[-1],
             (verifier_row.needs_user_action if verifier_row and verifier_row.needs_user_action else
              "Resolve verifier installation, adapter compatibility and resource blockers; no fallback is performed."))
        return None, rep
    usage = usage or UsageTracker(max_calls=cfg.max_calls, max_cost_usd=cfg.max_cost_usd)
    tb = Toolbox(generator=built.get("generator", gen), verifier=built.get("verifier"), light=built.get("light"),
                 grounder=built.get("grounder"), ocr=built.get("ocr"), clip=built.get("clip"), usage=usage,
                 residency=(ResidencyManager(cfg.memory_policy, MemoryMonitor(default_backend())) if cfg.manage_memory else None),
                 standard_cpu_mode=bool(cfg.standard_cpu_mode))
    if strategy == "self":
        tb.verifier = tb.generator
        tb.verification_strategy = "self"
        tb.verification_prompt_version = cfg.verification_prompt_version
        tb.verification_sequential_loading = True
        gen_spec = cfg.spec(roles.get("generator") or roles.get("light"))
        rep.roles.append(RoleStatus("verifier", gen_spec.key, gen_spec.kind, True,
                                    "same generation model instance selected for self-verification",
                                    status="self_verification_same_instance"))
    elif strategy == "cross_model":
        tb.verification_strategy = "cross_model"
        tb.verification_prompt_version = cfg.verification_prompt_version
        tb.verification_sequential_loading = bool(cfg.sequential_model_loading or cfg.standard_cpu_mode)
        gen_spec, ver_spec = cfg.spec(roles.get("generator") or roles.get("light")), cfg.spec(roles["verifier"])
        if gen_spec.family == ver_spec.family:
            tb.notes.append("cross-model verifier is a distinct checkpoint in the same family; family-level independence is not claimed")
        else:
            tb.notes.append("cross-model verifier is a separate checkpoint and model family; its predictions are not human ground truth")
    elif strategy == "disabled":
        tb.verification_strategy = "disabled"
        tb.verification_prompt_version = cfg.verification_prompt_version
        tb.verification_sequential_loading = bool(cfg.sequential_model_loading)
    if tb.verifier is None:
        verifier_row = next((r for r in rep.roles if r.role == "verifier"), None)
        if verifier_row is not None:
            tb.notes.append(f"independent verifier '{verifier_row.model}' is configured but unavailable ({verifier_row.status}): {verifier_row.reason}; "
                            "VLM-based claims remain uncertain and model-free evidence is not treated as proof for complex claims")
        else:
            tb.notes.append("no independent verifier configured: claims can only be checked with model-free evidence "
                            "(detector geometry, pixel statistics, OCR); VLM-based claims stay 'uncertain'")
    elif tb.independent_verifier() is None:
        tb.notes.append("the verifier belongs to the same model family as the generator, so its answers are not counted as independent evidence")
    if tb.grounder is None:
        tb.notes.append("no grounding model configured: no object boxes, geometry or detector evidence")
    return tb, rep


def requirements_for(mode: str, cfg: Optional[RegistryConfig] = None) -> List[str]:
    """Return execution requirements while identifying optional evidence roles clearly."""
    cfg = cfg or RegistryConfig(mode=mode)
    out: List[str] = []
    roles = default_roles(mode, cfg)
    for role, key in roles.items():
        try:
            s = cfg.spec(key)
        except KeyError:
            continue
        if role == "clip":
            out.append(f"optional evidence provider (CLIP): local image-text similarity checkpoint {s.model_id}; requires torch + transformers when used")
            continue
        if role == "grounder":
            out.append(f"optional grounding provider: local detector checkpoint {s.model_id}; requires torch + transformers when used")
            continue
        if role == "ocr":
            out.append(f"optional OCR provider: {s.model_id}; requires its configured local OCR runtime")
            continue
        if s.remote:
            out.append(f"{role}: hosted inference is disabled; select a local model")
        elif s.kind in ("hf_local", "zero_shot_detector", "florence2", "blip", "clip"):
            out.append(f"{role}: {s.model_id} must be present in the local Hugging Face cache; local-only; torch + transformers and image processor required")
        elif s.kind == "llama_cpp":
            out.append(f"{role}: configured GGUF model/projector and llama-server must be present; start the loopback server explicitly; no downloads")
        elif s.kind == "paddleocr":
            out.append("optional OCR provider: install paddleocr and paddlepaddle only if OCR is enabled")
    return out


def unload_all(tb: Toolbox) -> None:
    for m in (tb.generator, tb.verifier, tb.light, tb.grounder):
        try:
            if m is not None:
                m.unload()
        except Exception:  # noqa: BLE001
            pass
