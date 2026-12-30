#!/usr/bin/env python
"""Run paired TAVCI A-H experiments using an already-running local Qwen GGUF endpoint."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.gpu_memory import system_ram_bytes, gb
from src.llama_cpp_backend import GGUF_PROFILES, local_resource_snapshot
from src.model_registry import CATALOG, ModelSpec, RegistryConfig, build_toolbox
from src.verification import VerificationConfiguration, validate_model_pair
from src.model_router import get_mode
from src.understanding_pipeline import GLOBAL_PROMPT, UnderstandingConfig, UnderstandingPipeline
from src.claim_verifier import CLAIM_PARSER_VERSION, TARGET_INSPECTION_POLICY_VERSION, TARGET_INSPECTION_PROMPT
from src.tavci import DEFAULT_SELECTOR_WEIGHTS, DEFAULT_UNCERTAINTY_WEIGHTS, SELECTOR_ALGORITHM_ID, SELECTOR_ALGORITHM_VERSION
from src.vision_types import (INFERENCE_IMAGE_PREPROCESSING_POLICY, PARTIAL, SUPPORTED,
                              UNCERTAIN, UNSUPPORTED, prepare_inference_image_rgb)
from src.tavci_protocol import PROVENANCE_FIELDS, load_protocol_provenance
from src.runtime_provenance import (collect_runtime_provenance, nvidia_smi_identity,
    runtime_identity_for_hash, validate_runtime_provenance)
from src.llama_runtime_attestation import (LLAMA_CPP_BUILD_ID, MINIMUM_AVAILABLE_RAM_GIB,
    MINIMUM_FREE_VRAM_GIB, collect_binary_component_identities, sha256_file,
    sidecar_log_hash_matches, validate_binary_component_inventory)
from src.local_analyse_resource_policy import POLICY_ID as LOCAL_STANDARD_ANALYSE_POLICY_ID, load_policy as load_local_standard_analyse_policy
from src.llama_runtime_evidence import (parse_cuda_device_initialization,
    parse_model_layer_offload, reject_unverified_projector_log_placement)

CONDITIONS = ("A", "B", "C", "D", "E", "F", "G")
ANNOTATION_DECISION = {SUPPORTED: "retain", PARTIAL: "generalize", UNSUPPORTED: "reject", UNCERTAIN: "abstain"}


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_image_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read JSONL entries {image_id, path[, sha256]}; resolve paths beside manifest."""
    manifest = Path(path).resolve()
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Image manifest not found: {manifest}. Create a UTF-8 JSONL file with one row per image, "
            'for example: {"image_id":"pilot_01","path":"C:/path/to/your_image.jpg"}. '
            "Paths may be absolute or relative to the manifest file."
        )
    rows, seen = [], set()
    for line_no, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{manifest}:{line_no}: invalid JSON: {exc}. Use one object like "
                '{"image_id":"pilot_01","path":"C:/path/to/image.jpg"}; '
                "for Windows paths, use forward slashes or escape each backslash as \\\\."
            ) from exc
        if not isinstance(row, dict) or not row.get("image_id") or not row.get("path"):
            raise ValueError(f"{manifest}:{line_no}: each row requires image_id and path")
        image_id = str(row["image_id"])
        if image_id in seen:
            raise ValueError(f"duplicate image_id {image_id!r}")
        seen.add(image_id)
        image_path = Path(row["path"])
        if not image_path.is_absolute():
            image_path = manifest.parent / image_path
        image_path = image_path.resolve(strict=True)
        digest = _sha256_file(image_path)
        expected = row.get("sha256")
        if expected and str(expected).lower() != digest:
            raise ValueError(f"image hash mismatch for {image_id!r}")
        rows.append({"image_id": image_id, "path": image_path, "sha256": digest})
    if not rows:
        raise ValueError("image manifest is empty")
    return rows


def _stable_claim_id(claim: Mapping[str, Any]) -> str:
    assertion = str(claim.get("assertion_key") or claim.get("canonical_representation") or claim.get("text") or "")
    return "claim_" + hashlib.sha256(assertion.encode("utf-8")).hexdigest()[:16]


def _target_inspection_resolved(target: Mapping[str, Any]) -> bool:
    """A resolution requires a completed operation and independent binary evidence."""
    if not bool(target.get("inspection_completed")):
        return False
    result = target.get("final_inspection_result") or target.get("verdict") or {}
    if not bool(result.get("verified")) or result.get("status") not in {SUPPORTED, UNSUPPORTED}:
        return False
    return any(bool(evidence.get("independent")) for evidence in result.get("evidence", [])
               if isinstance(evidence, Mapping))


def _condition_config(condition: str, cfg: Mapping[str, Any], random_seed: int | None = None) -> dict[str, Any]:
    targeted_budget = int(cfg.get("targeted_inspection_call_budget", cfg.get("tavci_extra_call_budget", 0)))
    candidate_overflow = int(cfg.get("tavci_candidate_extra_call_budget", 0))
    common = {"mode": "fast", "base_call_budget": int(cfg["base_call_budget"]),
              "enhancement_extra_call_budget": 0,
              "caption_prompt": str(cfg.get("prompt", GLOBAL_PROMPT)),
              "targeted_inspection_call_budget": targeted_budget,
              "tavci_candidate_extra_call_budget": candidate_overflow,
              "tavci_grounder_query_limit": int(cfg.get("tavci_grounder_query_limit", 20)),
              "tavci_grounder_max_detections": int(cfg.get("tavci_grounder_max_detections", 20)),
              "tavci_transformations": list(cfg["transformations"]),
              "tavci_use_grounder": bool(cfg.get("evidence_provider_configuration", {}).get("owlv2", {}).get("enabled", False)),
              "tavci_use_ocr": bool(cfg.get("evidence_provider_configuration", {}).get("ocr", {}).get("enabled", False)),
              "tavci_selector_weights": {},
              "tavci_random_seed": random_seed,
              "formats": ["short"], "auto_escalate": False}
    verification_raw = cfg.get("verification")
    verification = VerificationConfiguration.from_mapping(verification_raw) if isinstance(verification_raw, Mapping) else None
    if verification is not None and verification.enabled:
        common.update(verification_strategy=verification.strategy,
                      verification_model_id=verification.verifier_model_id,
                      verification_prompt_version=verification.prompt_version,
                      verification_sequential_model_loading=verification.sequential_model_loading)
    options = {
        "A": dict(verify_claims=False, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=False, tavci_targeted_claim_limit=0, targeted_inspection_call_budget=0),
        "B": dict(verify_claims=True, enhancement_candidate_policy="always", enable_enhancement=True,
                  enhancement_extra_call_budget=int(cfg.get("enhancement_extra_call_budget", 0)),
                  enable_tavci=False, tavci_targeted_claim_limit=0, targeted_inspection_call_budget=0),
        "C": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=False, tavci_targeted_claim_limit=0, targeted_inspection_call_budget=0),
        "D": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=True, tavci_targeted_claim_limit=0, targeted_inspection_call_budget=0),
        "E": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=True, tavci_targeted_claim_limit=int(cfg["targeted_claim_limit"]),
                  targeted_inspection_call_budget=targeted_budget,
                  tavci_selector_strategy="tavci", tavci_selector_weights=dict(cfg.get("selector_weights", {}))),
        "F": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=True, tavci_targeted_claim_limit=int(cfg["targeted_claim_limit"]),
                  targeted_inspection_call_budget=targeted_budget,
                  tavci_selector_strategy="uncertainty_only",
                  tavci_selector_weights=dict(cfg.get("uncertainty_selector_weights", {}))),
        "G": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  enable_tavci=True, tavci_targeted_claim_limit=int(cfg["targeted_claim_limit"]),
                  targeted_inspection_call_budget=targeted_budget,
                  tavci_selector_strategy="random"),
        "H": dict(verify_claims=True, enhancement_candidate_policy="never", enable_enhancement=False,
                  targeted_inspection_call_budget=int(cfg.get("all_eligible_call_budget", 40)),
                  enable_tavci=True, tavci_targeted_claim_limit=int(cfg.get("all_eligible_target_limit", 1000)),
                  tavci_selector_strategy="all_eligible"),
    }
    if condition not in options:
        raise ValueError(f"unknown experiment condition: {condition}")
    return {**common, **options[condition], "tavci_condition_id": condition}


def _per_image_random_seed(config: Mapping[str, Any], image_row: Mapping[str, Any]) -> int:
    seed_source = _json_bytes({"configured_seed": int(config.get("random_seed", 17)),
                               "image_id": str(image_row["image_id"]), "image_sha256": str(image_row["sha256"])})
    return int.from_bytes(hashlib.sha256(seed_source).digest()[:8], "big")


def _validate_cuda_server_runtime(snapshot: Mapping[str, Any], cfg: Mapping[str, Any], generator: Any, *,
                                  local_operational_policy_id: str | None = None) -> dict[str, Any]:
    """Fail closed unless live llama.cpp identity and explicit CUDA/offload log evidence agree."""
    if not cfg.get("require_cuda", False):
        return {"required": False, "status": "not_required"}
    if not snapshot.get("gpu_available"):
        raise RuntimeError("CUDA runtime gate refused execution: PyTorch CUDA is unavailable")
    try:
        host_ram = float(snapshot.get("host_ram_available_gib"))
        free_vram = float(snapshot.get("gpu_vram_free_gib"))
    except (TypeError, ValueError):
        raise RuntimeError("CUDA runtime gate refused execution: current RAM or free-VRAM reading is unavailable")
    if local_operational_policy_id is not None:
        local_policy = load_local_standard_analyse_policy()
        if (local_operational_policy_id != LOCAL_STANDARD_ANALYSE_POLICY_ID
                or int(cfg.get("port", -1)) != 8091
                or str(cfg.get("llama_cpp_expected_alias", "")) != "tavci-qwen2.5-vl-3b"
                or cfg.get("context_size") != 2048 or cfg.get("gpu_layers") != 99
                or cfg.get("mmproj_offload") is not True or cfg.get("parallel") != 1):
            raise RuntimeError("CUDA runtime gate refused execution: local operating RAM policy is not bound to the reviewed Standard Qwen3B profile")
        minimum_ram = float(local_policy["minimum_available_ram_gib"])
    else:
        minimum_ram = max(MINIMUM_AVAILABLE_RAM_GIB, float(cfg.get("minimum_available_ram_gib", MINIMUM_AVAILABLE_RAM_GIB)))
    minimum_vram = max(MINIMUM_FREE_VRAM_GIB, float(cfg.get("minimum_free_vram_gib", MINIMUM_FREE_VRAM_GIB)))
    if not math.isfinite(host_ram) or host_ram < minimum_ram:
        floor_source = "local Standard Analyse" if local_operational_policy_id else "unchanged"
        raise RuntimeError(f"CUDA runtime gate refused execution: available host RAM {host_ram:.2f} GiB is below the {floor_source} {minimum_ram:.2f} GiB floor")
    if not math.isfinite(free_vram) or free_vram < minimum_vram:
        raise RuntimeError(f"CUDA runtime gate refused execution: free VRAM {free_vram:.2f} GiB is below the unchanged {minimum_vram:.2f} GiB floor")
    if getattr(generator, "provider", "") != "llama.cpp-local" or getattr(generator, "remote", True):
        raise RuntimeError("CUDA runtime gate refused execution: configured generator is not the local llama.cpp provider")
    describe = getattr(generator, "describe", None)
    if not callable(describe):
        raise RuntimeError("CUDA runtime gate refused execution: local provider exposes no runtime identity")
    details = describe()
    process = details.get("backend_process") or {}
    listener = details.get("current_listener") or {}
    profile = process.get("launch_profile") or {}
    expected_alias = str(cfg.get("llama_cpp_expected_alias", "tavci-qwen2.5-vl-3b"))
    expected_port = int(cfg.get("port", 8091))
    if (listener.get("listening") is not True or listener.get("host") != "127.0.0.1"
            or int(listener.get("port", -1)) != expected_port or not listener.get("pid")
            or not listener.get("executable_path") or not listener.get("process_create_time_epoch")):
        raise RuntimeError("CUDA runtime gate refused execution: current 127.0.0.1 listener PID/executable/creation identity is unavailable")
    if int(process.get("pid", -1)) != int(listener["pid"]):
        raise RuntimeError("CUDA runtime gate refused execution: server snapshot PID is not the current loopback listener PID")
    if not process.get("running") or not process.get("executable_path"):
        raise RuntimeError("CUDA runtime gate refused execution: live server executable identity is unavailable")
    if os.path.normcase(os.path.realpath(str(process["executable_path"]))) != os.path.normcase(os.path.realpath(str(listener["executable_path"]))):
        raise RuntimeError("CUDA runtime gate refused execution: backend executable differs from the current listener executable")
    if profile.get("alias") != expected_alias or int(profile.get("port", -1)) != expected_port:
        raise RuntimeError("CUDA runtime gate refused execution: live server profile alias/port does not match the required endpoint")
    if profile.get("host") != "127.0.0.1":
        raise RuntimeError("CUDA runtime gate refused execution: server is not bound strictly to loopback")
    if "gpu_layers" in cfg and int(profile.get("gpu_layers_requested", -1)) != int(cfg["gpu_layers"]):
        raise RuntimeError("CUDA runtime gate refused execution: live server GPU-layer request differs from reviewed configuration")
    if "mmproj_offload" in cfg and bool(profile.get("mmproj_offload_requested")) != bool(cfg["mmproj_offload"]):
        raise RuntimeError("CUDA runtime gate refused execution: live projector-offload request differs from reviewed configuration")
    if "context_size" in cfg and int(profile.get("context_size", -1)) != int(cfg["context_size"]):
        raise RuntimeError("CUDA runtime gate refused execution: live server context size differs from reviewed configuration")
    if "parallel" in cfg and int(profile.get("parallel", -1)) != int(cfg["parallel"]):
        raise RuntimeError("CUDA runtime gate refused execution: live server parallelism differs from reviewed configuration")
    # The adapter's launch_profile describes the configuration it was built
    # with; it is not proof of the arguments used by the process listening on
    # the port. Bind the live command line to that profile as well.
    command_line = listener.get("cmdline")
    if not isinstance(command_line, list) or not command_line or not all(isinstance(x, str) for x in command_line):
        raise RuntimeError("CUDA runtime gate refused execution: live server command line is unavailable")

    def command_values(option: str) -> list[str]:
        values = []
        for index, item in enumerate(command_line):
            if item == option:
                if index + 1 >= len(command_line):
                    raise RuntimeError(f"CUDA runtime gate refused execution: live server command line has incomplete {option}")
                values.append(command_line[index + 1])
        return values

    expected_args = {
        "--host": "127.0.0.1", "--port": str(expected_port),
        "--alias": expected_alias,
        "--ctx-size": str(int(cfg.get("context_size", profile.get("context_size", -1)))),
        "--n-gpu-layers": str(int(cfg.get("gpu_layers", profile.get("gpu_layers_requested", -1)))),
        "--parallel": str(int(cfg.get("parallel", profile.get("parallel", -1)))),
    }
    for option, expected in expected_args.items():
        values = command_values(option)
        if len(values) != 1 or values[0] != expected:
            raise RuntimeError(f"CUDA runtime gate refused execution: live server command line {option} differs from reviewed configuration")
    for option, profile_key in (("--model", "model_path"), ("--mmproj", "projector_path")):
        values = command_values(option)
        if len(values) != 1 or not os.path.exists(values[0]) or not os.path.exists(str(profile.get(profile_key) or "")):
            raise RuntimeError(f"CUDA runtime gate refused execution: live server command line {option} identity is unavailable")
        if os.path.normcase(os.path.realpath(values[0])) != os.path.normcase(os.path.realpath(str(profile[profile_key]))):
            raise RuntimeError(f"CUDA runtime gate refused execution: live server command line {option} differs from the attached model profile")
    has_projector_offload = "--mmproj-offload" in command_line
    has_no_projector_offload = "--no-mmproj-offload" in command_line
    expected_projector_offload = bool(cfg.get("mmproj_offload", profile.get("mmproj_offload_requested", False)))
    if (has_projector_offload == has_no_projector_offload
            or has_projector_offload != expected_projector_offload):
        raise RuntimeError("CUDA runtime gate refused execution: live server command line projector-offload setting differs from reviewed configuration")
    available = getattr(generator, "available", None)
    if callable(available):
        ok, reason = available()
        if not ok:
            raise RuntimeError(f"CUDA runtime gate refused execution: model alias health check failed: {reason}")

    attestation_value = (cfg.get("llama_cpp_attestation_path") or os.environ.get("EAIC_LLAMA_SERVER_ATTESTATION"))
    if not attestation_value:
        raise RuntimeError("CUDA runtime gate refused execution: set EAIC_LLAMA_SERVER_ATTESTATION to the launcher runtime sidecar")
    attestation_path = Path(attestation_value).expanduser().resolve()
    if not attestation_path.is_file():
        raise RuntimeError(f"CUDA runtime gate refused execution: launcher runtime sidecar not found: {attestation_path}")
    try:
        attestation = json.loads(attestation_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise RuntimeError(f"CUDA runtime gate refused execution: invalid launcher runtime sidecar: {exc}") from exc
    if attestation.get("schema_version") != 3:
        raise RuntimeError("CUDA runtime gate refused execution: legacy or unsupported sidecar schema lacks version-3 runtime provenance")
    if not isinstance(attestation.get("launch_id"), str) or not attestation["launch_id"]:
        raise RuntimeError("CUDA runtime gate refused execution: version-3 launch UUID is missing")
    expected_build_id = str(cfg.get("llama_cpp_expected_build_id") or "")
    if not expected_build_id:
        raise RuntimeError("CUDA runtime gate refused execution: reviewed llama.cpp build identifier is missing from configuration")
    if attestation.get("server_build_id") != expected_build_id:
        raise RuntimeError("CUDA runtime gate refused execution: sidecar build identity differs from reviewed configuration")
    def same_path(a: Any, b: Any) -> bool:
        return bool(a and b and os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b))))
    if int(attestation.get("server_pid", -1)) != int(listener["pid"]):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar PID does not identify the current listening server process")
    if attestation.get("alias") != expected_alias or int(attestation.get("port", -1)) != expected_port:
        raise RuntimeError("CUDA runtime gate refused execution: sidecar model alias/port mismatch")
    if attestation.get("host") != "127.0.0.1" or not same_path(attestation.get("executable_path"), process.get("executable_path")):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar executable or loopback identity mismatch")
    if not same_path(attestation.get("executable_path"), listener.get("executable_path")):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar executable differs from the current listener executable")
    launch_fields = (("context_size", "context_size", int),
                     ("gpu_layers_requested", "gpu_layers", int),
                     ("mmproj_offload_requested", "mmproj_offload", bool),
                     ("parallel", "parallel", int))
    for sidecar_key, config_key, cast in launch_fields:
        if config_key in cfg:
            try:
                raw_value = attestation[sidecar_key]
                if cast is bool and type(raw_value) is not bool:
                    raise TypeError("expected a JSON boolean")
                if cast is int and (type(raw_value) is not int):
                    raise TypeError("expected a JSON integer")
                sidecar_value = cast(raw_value)
                config_value = cast(cfg[config_key])
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(f"CUDA runtime gate refused execution: sidecar launch field {sidecar_key} is missing or invalid") from exc
            if sidecar_value != config_value:
                raise RuntimeError(f"CUDA runtime gate refused execution: sidecar {sidecar_key} differs from reviewed configuration")
    if not same_path(attestation.get("model_path"), profile.get("model_path")) or not same_path(attestation.get("projector_path"), profile.get("projector_path")):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar model/projector paths do not match the attached server")
    model_path = Path(str(attestation.get("model_path") or ""))
    projector_path = Path(str(attestation.get("projector_path") or ""))
    model_digest = str(attestation.get("model_sha256") or "").lower()
    projector_digest = str(attestation.get("projector_sha256") or "").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", model_digest) or not model_path.is_file() or sha256_file(model_path) != model_digest:
        raise RuntimeError("CUDA runtime gate refused execution: current model file hash differs from version-3 sidecar")
    if not re.fullmatch(r"[0-9a-f]{64}", projector_digest) or not projector_path.is_file() or sha256_file(projector_path) != projector_digest:
        raise RuntimeError("CUDA runtime gate refused execution: current projector file hash differs from version-3 sidecar")
    for config_key, actual_digest, label in (("llama_cpp_expected_model_sha256", model_digest, "model"),
                                              ("llama_cpp_expected_projector_sha256", projector_digest, "projector")):
        expected_digest = str(cfg.get(config_key) or "").lower()
        if expected_digest and expected_digest != actual_digest:
            raise RuntimeError(f"CUDA runtime gate refused execution: {label} digest differs from reviewed configuration")
    listener_create_time = float(listener["process_create_time_epoch"])
    sidecar_create_time = float(attestation.get("process_create_time_epoch", 0))
    if (not math.isfinite(listener_create_time) or not math.isfinite(sidecar_create_time)
            or sidecar_create_time <= 0 or abs(listener_create_time - sidecar_create_time) > 2.0):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar creation time differs from current listener identity")
    try:
        import psutil
        live_process = psutil.Process(int(process["pid"]))
        live_create_time = float(live_process.create_time())
        expected_create_time = float(attestation.get("process_create_time_epoch", 0))
    except Exception as exc:
        raise RuntimeError(f"CUDA runtime gate refused execution: live process creation identity is unavailable: {exc}") from exc
    if expected_create_time <= 0 or abs(live_create_time - expected_create_time) > 2.0:
        raise RuntimeError("CUDA runtime gate refused execution: sidecar process creation time does not match live PID")
    sidecar_exe_hash = str(attestation.get("executable_sha256") or "").lower()
    exe_path = Path(str(process.get("executable_path") or ""))
    if not re.fullmatch(r"[0-9a-f]{64}", sidecar_exe_hash) or not exe_path.is_file():
        raise RuntimeError("CUDA runtime gate refused execution: executable hash identity is unavailable")
    if _sha256_file(exe_path) != sidecar_exe_hash:
        raise RuntimeError("CUDA runtime gate refused execution: executable hash differs from launcher sidecar")
    expected_executable_sha256 = str(cfg.get("llama_cpp_expected_executable_sha256") or "").lower()
    if expected_executable_sha256 and sidecar_exe_hash != expected_executable_sha256:
        raise RuntimeError("CUDA runtime gate refused execution: executable hash differs from reviewed build configuration")
    expected_executable = cfg.get("llama_server_executable") or os.environ.get("EAIC_LLAMA_SERVER")
    if expected_executable and not same_path(expected_executable, process.get("executable_path")):
        raise RuntimeError("CUDA runtime gate refused execution: attached server executable differs from configured llama-server")
    if Path(str(process.get("executable_path") or "")).name.casefold() not in {"llama-server.exe", "llama-server"}:
        raise RuntimeError("CUDA runtime gate refused execution: current listener executable is not a llama-server binary")
    effective_command_line = attestation.get("effective_command_line")
    if (not isinstance(effective_command_line, list) or not effective_command_line
            or not all(isinstance(value, str) for value in effective_command_line)
            or effective_command_line != command_line):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar effective command line differs from current listener arguments")
    diagnostic = attestation.get("diagnostic_logging")
    if not isinstance(diagnostic, Mapping) or type(diagnostic.get("enabled")) is not bool or not isinstance(diagnostic.get("arguments"), list):
        raise RuntimeError("CUDA runtime gate refused execution: diagnostic logging configuration is missing or malformed")
    if diagnostic["enabled"] is True:
        if diagnostic.get("verbosity") != 5 or diagnostic.get("arguments") != ["-lv", "5"] or command_values("-lv") != ["5"]:
            raise RuntimeError("CUDA runtime gate refused execution: diagnostic logging sidecar and live command-line settings disagree")
    elif diagnostic.get("verbosity") is not None or diagnostic.get("arguments") != [] or command_values("-lv"):
        raise RuntimeError("CUDA runtime gate refused execution: disabled diagnostic logging conflicts with live command line")
    gguf_dir = os.environ.get("EAIC_GGUF_DIR") or cfg.get("gguf_dir")
    if gguf_dir:
        gguf_root = Path(gguf_dir)
        if not gguf_root.is_absolute():
            gguf_root = ROOT / gguf_root
        profile_spec = GGUF_PROFILES["qwen2.5-vl-3b"]
        expected_model_path = gguf_root / profile_spec.model_file
        expected_projector_path = gguf_root / profile_spec.mmproj_file
        if not same_path(expected_model_path, profile.get("model_path")) or not same_path(expected_projector_path, profile.get("projector_path")):
            raise RuntimeError("CUDA runtime gate refused execution: attached model/projector paths differ from Qwen3B configuration")
    binary_inventory = attestation.get("binary_component_inventory")
    inventory_issues = validate_binary_component_inventory(binary_inventory)
    if inventory_issues:
        raise RuntimeError("CUDA runtime gate refused execution: " + "; ".join(inventory_issues))
    live_inventory = collect_binary_component_identities(exe_path, int(listener["pid"]))
    live_issues = validate_binary_component_inventory(live_inventory)
    if live_issues:
        raise RuntimeError("CUDA runtime gate refused execution: current process DLL inventory is incomplete: " + "; ".join(live_issues))
    def loaded_component_map(value: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
        return {str(row.get("name", "")).casefold():
                (os.path.normcase(os.path.realpath(str(row.get("path") or ""))), str(row.get("sha256") or "").lower())
                for row in value.get("modules", []) if isinstance(row, Mapping) and row.get("loaded") is True}
    if loaded_component_map(binary_inventory) != loaded_component_map(live_inventory):
        raise RuntimeError("CUDA runtime gate refused execution: loaded DLL paths or hashes differ from launch-time inventory")
    log_paths = [attestation.get("stdout_log"), attestation.get("stderr_log")]
    if not all(path and Path(path).is_file() for path in log_paths):
        raise RuntimeError("CUDA runtime gate refused execution: one or more attested startup-log snapshots are missing")
    log_stem = attestation_path.name.removesuffix(".runtime.json")
    stdout_path, stderr_path = (Path(path).resolve() for path in log_paths)
    if (not log_stem.startswith("llama-qwen3b-")
            or stdout_path.parent != attestation_path.parent
            or stderr_path.parent != attestation_path.parent
            or stdout_path.name != f"{log_stem}.stdout.log"
            or stderr_path.name != f"{log_stem}.stderr.log"):
        raise RuntimeError("CUDA runtime gate refused execution: sidecar and immutable startup snapshots do not share one launch UUID")
    if attestation.get("launch_id") != log_stem.removeprefix("llama-qwen3b-"):
        raise RuntimeError("CUDA runtime gate refused execution: launch UUID differs between sidecar and startup snapshots")
    snapshots = attestation.get("startup_log_snapshots")
    if not isinstance(snapshots, Mapping):
        raise RuntimeError("CUDA runtime gate refused execution: immutable startup-log hashes are missing")
    for field, snapshot_path in (("stdout", stdout_path), ("stderr", stderr_path)):
        record = snapshots.get(field)
        if not isinstance(record, Mapping) or not same_path(record.get("path"), snapshot_path):
            raise RuntimeError(f"CUDA runtime gate refused execution: {field} startup-log identity is malformed")
        if not sidecar_log_hash_matches(attestation, field):
            raise RuntimeError(f"CUDA runtime gate refused execution: {field} startup-log snapshot hash/size mismatch or stale file")
    for field, snapshot_path in (("stdout_capture_log", stdout_path), ("stderr_capture_log", stderr_path)):
        capture = Path(str(attestation.get(field) or ""))
        if not capture.is_file() or capture.stat().st_size < snapshot_path.stat().st_size:
            raise RuntimeError(f"CUDA runtime gate refused execution: complete {field} stream capture is missing or shorter than its startup snapshot")
    log_text = "\n".join(Path(path).read_text(encoding="utf-8", errors="replace") for path in log_paths)
    build_id = str(attestation.get("server_build_id") or "")
    model_path = str(attestation.get("model_path") or "")
    projector_path = str(attestation.get("projector_path") or "")
    model_section, projector_section = _llama_load_event_sections(log_text, model_path, projector_path)
    _validate_cuda_placement_evidence_then_projector_gate(
        log_text, model_section, projector_section, model_path, projector_path, build_id, cfg)


def _is_path_character(value: str) -> bool:
    return bool(value) and (value.isalnum() or value in "_-.\\/:" )


def _exact_path_occurrences(text: str, expected_path: str) -> int:
    """Count exact path tokens, rejecting suffix/prefix lookalikes such as .bak."""
    if not isinstance(text, str) or not expected_path:
        return 0
    haystack = text.replace("/", "\\").casefold()
    needle = expected_path.replace("/", "\\").casefold()
    total = 0
    offset = 0
    while True:
        index = haystack.find(needle, offset)
        if index < 0:
            return total
        before = haystack[index - 1] if index else ""
        end = index + len(needle)
        after = haystack[end] if end < len(haystack) else ""
        if not _is_path_character(before) and not _is_path_character(after):
            total += 1
        offset = index + max(1, len(needle))


def _find_unique_path_anchor(lines: list[str], expected_path: str, label: str,
                             anchor_pattern: re.Pattern[str]) -> int:
    if not expected_path:
        raise RuntimeError(f"CUDA runtime gate refused execution: configured {label} path is missing")
    occurrences = [(index, _exact_path_occurrences(line, expected_path))
                   for index, line in enumerate(lines)]
    occurrences = [(index, count) for index, count in occurrences if count]
    total = sum(count for _, count in occurrences)
    if total != 1 or len(occurrences) != 1:
        raise RuntimeError(f"CUDA runtime gate refused execution: expected one exact, unambiguous {label} path entry in server logs")
    index = occurrences[0][0]
    if not anchor_pattern.search(lines[index]):
        raise RuntimeError(f"CUDA runtime gate refused execution: configured {label} path is not in its verified load-event anchor")
    return index


def _llama_load_event_sections(log_text: str, model_path: str, projector_path: str) -> tuple[str, str]:
    """Extract path-bound model and projector sections from one ordered load event.

    A section starts only at the exact build-observed load anchor. The language
    model section ends at the projector anchor, so projector messages cannot
    satisfy the model layer parser. The projector section ends before the first
    observed initialization/readiness boundary, so appended post-start text is
    outside the load event. Missing, repeated, reordered, or path-lookalike anchors
    are rejected.
    """
    if not isinstance(log_text, str) or not log_text:
        raise RuntimeError("CUDA runtime gate refused execution: startup log is missing")
    lines = log_text.splitlines()
    model_anchor = _find_unique_path_anchor(
        lines, model_path, "model", re.compile(r"\bload_model:\s+loading model\s+['\"]", re.I))
    projector_anchor = _find_unique_path_anchor(
        lines, projector_path, "projector", re.compile(r"\bload_model:\s+loaded multimodal model,\s*['\"]", re.I))
    if projector_anchor <= model_anchor:
        raise RuntimeError("CUDA runtime gate refused execution: projector load anchor is not ordered after the configured model load")
    if any(re.search(r"\bload_model:\s+loading model\s+['\"]", line, re.I)
           for line in lines[model_anchor + 1:projector_anchor]):
        raise RuntimeError("CUDA runtime gate refused execution: multiple model-load events overlap the configured Qwen/projector pair")
    if any(re.search(r"\b(?:server_run_i:\s*model loaded|server_on_li:\s*listening)\b", line, re.I)
           for line in lines[model_anchor + 1:projector_anchor]):
        raise RuntimeError("CUDA runtime gate refused execution: model readiness occurs before the configured projector load")
    boundaries = [index for index in range(projector_anchor + 1, len(lines))
                  if re.search(r"\b(?:load_model:\s+initializing\b|server_run_i:\s*model loaded\b|server_on_li:\s*listening\b)", lines[index], re.I)]
    if not boundaries:
        raise RuntimeError("CUDA runtime gate refused execution: projector load event lacks an initialization/readiness boundary")
    boundary = boundaries[0]
    if any(re.search(r"\bload_model:\s+loaded multimodal model,\s*['\"]", line, re.I)
           for line in lines[projector_anchor + 1:boundary]):
        raise RuntimeError("CUDA runtime gate refused execution: another multimodal projector load overlaps this model-load event")
    model_section = "\n".join(lines[model_anchor:projector_anchor])
    projector_section = "\n".join(lines[projector_anchor:boundary])
    return model_section, projector_section


def _validate_projector_gpu_placement(projector_section: str, expected_projector_path: str,
                                      build_id: str = LLAMA_CPP_BUILD_ID) -> None:
    """The current build has no verified positive profile; CUDA-required runs block here."""
    try:
        reject_unverified_projector_log_placement(projector_section, expected_projector_path, build_id)
    except ValueError as exc:
        raise RuntimeError(f"CUDA runtime gate refused execution: {exc}") from exc
    raise RuntimeError("CUDA runtime gate refused execution: projector GPU placement is unsupported and must remain blocked")


def _validate_cuda_placement_evidence_then_projector_gate(
        log_text: str, model_section: str, projector_section: str, model_path: str,
        projector_path: str, build_id: str, cfg: Mapping[str, Any]) -> None:
    """Validate CUDA and model-layer evidence, then stop at the unsupported projector gate.

    The installed build has no verified projector placement profile. Keeping this
    ordered gate explicit prevents CUDA discovery or model offload from yielding a
    nominal complete-runtime success result.
    """
    try:
        parse_cuda_device_initialization(log_text, build_id)
        layer_evidence = parse_model_layer_offload(model_section, build_id)
    except ValueError as exc:
        raise RuntimeError(f"CUDA runtime gate refused execution: {exc}") from exc
    if (_exact_path_occurrences(model_section, model_path) != 1
            or not re.search(r"\bload_model:\s+loading model\s+['\"]", model_section, re.I)):
        raise RuntimeError("CUDA runtime gate refused execution: model-layer evidence is not inside the unique configured model-load section")
    if (_exact_path_occurrences(projector_section, projector_path) != 1
            or not re.search(r"\bload_model:\s+loaded multimodal model,\s*['\"]", projector_section, re.I)):
        raise RuntimeError("CUDA runtime gate refused execution: projector evidence is not inside the unique configured multimodal-load section")
    _validate_model_layer_placement(layer_evidence, cfg)
    _validate_projector_gpu_placement(projector_section, projector_path, build_id)
    raise AssertionError("Projector validator returned without verified evidence; CUDA readiness must remain blocked.")


def _validate_model_layer_placement(evidence: Mapping[str, Any], cfg: Mapping[str, Any]) -> tuple[int, int]:
    """Apply the configured placement floor to a parsed, model-scoped log record."""
    actual, total = evidence.get("actual_gpu_layers_offloaded"), evidence.get("total_model_layers")
    if type(actual) is not int or type(total) is not int or total <= 0 or actual < 0 or actual > total:
        raise RuntimeError("CUDA runtime gate refused execution: actual model-layer placement counts are missing or invalid")
    try:
        minimum = max(1, int(cfg.get("cuda_minimum_actual_gpu_layers", 1)))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("CUDA runtime gate refused execution: configured minimum actual GPU layers is invalid") from exc
    if actual < minimum:
        raise RuntimeError("CUDA runtime gate refused execution: server log does not prove the minimum actual model-layer GPU offload")
    if cfg.get("cuda_require_full_model_offload", False) and actual != total:
        raise RuntimeError("CUDA runtime gate refused execution: configured GPU-layer policy requires explicit full model-layer offload")
    return actual, total

def _preflight(snapshot: Mapping[str, Any], cfg: Mapping[str, Any]) -> None:
    ram_policy = _ram_policy(cfg)
    minimum_ram = ram_policy["effective_threshold_gib"]
    # The Qwen3B pilot's configured 2 GiB free-VRAM floor is a hard minimum.
    minimum_vram = max(2.0, float(cfg.get("minimum_free_vram_gib", 2.0)))
    if cfg.get("require_cuda", False) and not snapshot.get("gpu_available"):
        raise RuntimeError("resource preflight refused execution: PyTorch CUDA is required but unavailable")
    ram = snapshot.get("host_ram_available_gib")
    if minimum_ram and (ram is None or float(ram) < minimum_ram):
        raise RuntimeError(
            f"resource preflight refused execution: available host RAM {ram!r} GiB is below "
            f"{minimum_ram:.2f} GiB (Windows reserve {ram_policy['windows_reserve_gib']:.2f} GiB + "
            f"provisional pilot headroom {ram_policy['operating_headroom_gib']:.2f} GiB)"
        )
    vram = snapshot.get("gpu_vram_free_gib")
    if minimum_vram and (vram is None or float(vram) < minimum_vram):
        raise RuntimeError(f"resource preflight refused execution: free GPU VRAM {vram!r} GiB is below {minimum_vram:.2f} GiB")
    providers = cfg.get("evidence_provider_configuration", {})
    extra_host = sum(float(providers.get(k, {}).get("estimated_host_ram_gib", 0.0))
                     for k in ("owlv2", "clip", "ocr", "distinct_vlm")
                     if providers.get(k, {}).get("enabled"))
    if extra_host and (ram is None or float(ram) < minimum_ram + extra_host):
        raise RuntimeError(f"resource preflight refused optional local evidence providers: available host RAM {ram!r} GiB; "
                           f"requires pilot threshold {minimum_ram:.2f} GiB plus provisional provider estimate {extra_host:.2f} GiB")
    extra_vram = sum(float(providers.get(k, {}).get("estimated_gpu_vram_gib", 0.0))
                     for k in ("owlv2", "clip", "ocr", "distinct_vlm")
                     if providers.get(k, {}).get("enabled") and providers.get(k, {}).get("device", "cpu") == "cuda")
    if extra_vram and (vram is None or float(vram) < minimum_vram + extra_vram):
        raise RuntimeError(f"resource preflight refused optional local evidence providers: free GPU VRAM {vram!r} GiB; "
                           f"requires {minimum_vram + extra_vram:.2f} GiB including provisional provider estimates")


def _ram_policy(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Keep Windows reserve >=3 GiB and report provisional single-image pilot headroom."""
    reserve = max(3.0, float(cfg.get("windows_ram_reserve_gib", 3.0)))
    headroom = max(0.0, float(cfg.get("inference_operating_headroom_gib", 1.0)))
    configured = max(0.0, float(cfg.get("minimum_available_ram_gib", reserve + headroom)))
    threshold = max(configured, reserve + headroom)
    return {"windows_reserve_gib": reserve, "operating_headroom_gib": headroom,
            "configured_minimum_available_gib": configured, "effective_threshold_gib": threshold,
            "headroom_status": "provisional estimate; replace with measured Qwen3B incremental inference and runner memory"}


def _run_hash(config: Mapping[str, Any], prompt: str, model_identity: Mapping[str, Any],
              image_records: Sequence[Mapping[str, Any]],
              protocol_provenance: Mapping[str, Any] | None = None,
              runtime_provenance: Mapping[str, Any] | None = None) -> str:
    protocol_identity = {key: str((protocol_provenance or {}).get(key) or "") for key in PROVENANCE_FIELDS}
    return hashlib.sha256(_json_bytes({"config": dict(config), "prompt": prompt, "model": dict(model_identity),
        "runtime_identity": runtime_identity_for_hash(runtime_provenance or {}),
        "annotation_protocol_provenance": protocol_identity,
        "implementation_versions": {"claim_parser": CLAIM_PARSER_VERSION,
                                     "target_inspection_policy": TARGET_INSPECTION_POLICY_VERSION},
        "target_inspection_prompt_sha256": hashlib.sha256(TARGET_INSPECTION_PROMPT.encode("utf-8")).hexdigest(),
        "images": [{"image_id": r["image_id"], "sha256": r["sha256"]} for r in image_records]})).hexdigest()


def _enforce_image_limit(image_records: Sequence[Mapping[str, Any]], cfg: Mapping[str, Any]) -> None:
    image_limit = int(cfg.get("max_images_per_run", 0))
    if image_limit > 0 and len(image_records) > image_limit:
        raise ValueError(f"config allows at most {image_limit} image(s); manifest contains {len(image_records)}")


def _decision_for(verdict: Mapping[str, Any] | None, condition: str) -> str:
    if condition == "A" or verdict is None:
        return "retain"
    if not verdict.get("verified", False):
        return "abstain"
    return ANNOTATION_DECISION.get(verdict.get("status"), "abstain")


def _resource_record(tb: Any) -> dict[str, Any]:
    current = local_resource_snapshot()
    # External llama-server process RSS/GPU usage is deliberately not inferred
    # from the Python/PyTorch process. The registry adapter reports only owned PID.
    generator = tb.generator.describe()
    backend = generator.get("backend_process", {})
    pid = backend.get("pid") if backend.get("owned_by_this_process") else None
    server_rss = backend.get("rss_gib") if pid is not None else None
    server_gpu = backend.get("gpu_memory_mib") if pid is not None else None
    total_b, available_b = system_ram_bytes()
    return {**current, "host_ram_total_gib": gb(total_b),
            "host_ram_available_gib": gb(available_b) if available_b is not None else current.get("host_ram_available_gib"),
            "llama_server_pid": pid, "llama_server_owned_by_runner": False,
            "llama_server_rss_gib": server_rss,
            "llama_server_gpu_memory_mib": server_gpu,
            "python_torch_cuda_memory_is_server_memory": False,
            "peak_system_ram_gb": None,
            "per_process_gpu_memory_gb": (float(server_gpu) / 1024.0 if server_gpu is not None else None)}


def _check_resume(output: Path, run_hash: str, resume: bool) -> set[tuple[str, str]]:
    manifest_path = output / "run_manifest.json"
    recorded_run_uuid = None
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old.get("run_hash") != run_hash:
            raise ValueError("output directory belongs to an incompatible model/prompt/config/image run; use a new output directory")
        recorded_run_uuid = str(old.get("run_uuid") or "")
        try:
            if str(uuid.UUID(recorded_run_uuid)) != recorded_run_uuid:
                raise ValueError("noncanonical UUID")
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("output run manifest lacks a valid execution UUID; use a new output directory") from exc
        if not resume:
            raise FileExistsError("output already has a compatible run; pass --resume or choose a new directory")
    elif resume and any(output.iterdir()):
        raise ValueError("cannot resume: output directory has files but no compatible run_manifest.json")
    done = set()
    record_path = output / "records.jsonl"
    if resume and record_path.exists():
        for line in record_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("run_hash") != run_hash:
                    raise ValueError("record run hash does not match requested run")
                if row.get("run_uuid") != recorded_run_uuid:
                    raise ValueError("record run UUID does not match run manifest; stale or mixed records cannot be resumed")
                if row.get("status") == "complete":
                    done.add((str(row["image_id"]), str(row["condition"])))
    return done


def run_conditions(image_records: Sequence[Mapping[str, Any]], config: Mapping[str, Any], output_dir: str | Path,
                   toolbox: Any, *, run_hash: str | None = None, resume: bool = False,
                   resource_probe: Callable[[], Mapping[str, Any]] = local_resource_snapshot,
                   run_uuid: str | None = None,
                   protocol_provenance: Mapping[str, Any] | None = None,
                   runtime_provenance: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run A-G, and optional H, sequentially. Scripted toolboxes are for unit tests only."""
    protocol_provenance = dict(protocol_provenance or load_protocol_provenance())
    protocol_identity = {key: str(protocol_provenance[key]) for key in PROVENANCE_FIELDS}
    runtime_provenance = dict(runtime_provenance or collect_runtime_provenance(
        backend_description=toolbox.generator.describe()))
    runtime_issues = validate_runtime_provenance(runtime_provenance)
    if runtime_issues:
        raise ValueError("invalid run runtime provenance: " + "; ".join(runtime_issues))
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    if resume and manifest_path.exists():
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        old_protocol = old_manifest.get("annotation_protocol_provenance") or {}
        if any(str(old_protocol.get(key) or "") != protocol_identity[key] for key in PROVENANCE_FIELDS):
            raise ValueError("cannot resume: annotation protocol or template provenance changed; use a new output directory")
        old_runtime = old_manifest.get("runtime_provenance") or {}
        if runtime_identity_for_hash(old_runtime) != runtime_identity_for_hash(runtime_provenance):
            raise ValueError("cannot resume: runtime software, hardware identity, or attestation changed; use a new output directory")
        runtime_provenance = dict(old_runtime)
        recorded_run_uuid = old_manifest.get("run_uuid")
        if not recorded_run_uuid:
            raise ValueError("cannot resume a run without its execution UUID; use a new output directory")
        try:
            recorded_run_uuid = str(uuid.UUID(str(recorded_run_uuid)))
        except (ValueError, TypeError, AttributeError) as exc:
            raise ValueError("existing run manifest has an invalid execution UUID") from exc
        if run_uuid and str(uuid.UUID(str(run_uuid))) != recorded_run_uuid:
            raise ValueError("provided execution UUID does not match the existing run manifest")
        run_uuid = recorded_run_uuid
    else:
        run_uuid = str(uuid.UUID(str(run_uuid))) if run_uuid else str(uuid.uuid4())
    canonical = dict(config)
    prompt = str(config.get("prompt", GLOBAL_PROMPT))
    run_hash = run_hash or hashlib.sha256(_json_bytes({"config": canonical, "prompt": prompt,
        "model": toolbox.generator.describe(), "runtime_identity": runtime_identity_for_hash(runtime_provenance),
        "annotation_protocol_provenance": protocol_identity,
        "images": [{"image_id": r["image_id"], "sha256": r["sha256"]} for r in image_records]})).hexdigest()
    done = _check_resume(output, run_hash, resume)
    conditions = list(CONDITIONS) + (["H"] if bool(canonical.get("include_all_eligible_reference", False)) else [])
    manifest = {"schema": "tavci_ablation_run_v5", "run_hash": run_hash, "run_uuid": run_uuid,
                "implementation_versions": {"claim_parser": CLAIM_PARSER_VERSION,
                                             "target_inspection_policy": TARGET_INSPECTION_POLICY_VERSION},
                "target_inspection_prompt": TARGET_INSPECTION_PROMPT,
                "target_inspection_prompt_sha256": hashlib.sha256(TARGET_INSPECTION_PROMPT.encode("utf-8")).hexdigest(),
                "annotation_protocol_provenance": protocol_identity,
                "annotation_protocol_files": {"protocol": protocol_provenance["annotation_protocol_path"],
                    "template": protocol_provenance["annotation_template_path"],
                    "guide": protocol_provenance["annotation_guide_path"],
                    "analysis_plan": protocol_provenance["analysis_plan_path"]},
                "software_source_sha256_manifest": canonical.get("software_source_sha256_manifest", {}),
                "software_configuration_sha256_manifest": canonical.get("software_configuration_sha256_manifest", {}),
                "software_dependency_inputs": canonical.get("software_dependency_inputs", {}),
                "created_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "execution": "sequential local loopback only; runner never starts llama-server or downloads models",
                "model": toolbox.generator.describe(), "model_provenance": canonical.get("model_provenance", {}),
                "verification_provenance": _verification_provenance(canonical, toolbox),
                "runtime_provenance": runtime_provenance,
                "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "configuration": canonical,
                "images": [{"image_id": r["image_id"], "sha256": r["sha256"]} for r in image_records],
                "conditions": {c: _condition_config(c, canonical, 0) for c in conditions},
                "selector": {"algorithm_id": "tavci-claim-priority", "algorithm_version": "1.0.0",
                             "weights": canonical.get("selector_weights", {}),
                             "uncertainty_only_weights": canonical.get("uncertainty_selector_weights", {}),
                             "strategies_by_condition": {c: _condition_config(c, canonical, 0).get("tavci_selector_strategy", "disabled")
                                                          for c in conditions},
                             "random_seed_base": int(canonical.get("random_seed", 17)),
                             "target_claim_limit_k": int(canonical.get("targeted_claim_limit", 0)),
                            "targeted_call_budget": int(canonical.get("targeted_inspection_call_budget",
                                canonical.get("tavci_extra_call_budget", 0))),
                             "tie_breaking": "priority descending then stable claim record ID ascending; random uses seeded shuffle of assertion-key-sorted pool"},
                "evidence_providers": canonical.get("evidence_provider_configuration", {}),
                "verification_interpretation": "same-generator Qwen probes are never independent; OWLv2 detections and CLIP similarity are fallible local signals, not proof; distinct-family independence is claimed only for a configured different-family VLM"}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    records_file = output / "records.jsonl"
    prediction_rows: list[dict[str, Any]] = []
    occurrence_rows: list[dict[str, Any]] = []
    for image_row in image_records:
        with Image.open(image_row["path"]) as source:
            image = prepare_inference_image_rgb(source)
            width, height = image.size
        per_image_seed = _per_image_random_seed(canonical, image_row)
        for condition in conditions:
            key = (str(image_row["image_id"]), condition)
            if key in done:
                continue
            before_calls = len(toolbox.usage.calls)
            before_regions = toolbox.usage.regions_inspected
            before_notes = len(toolbox.notes)
            start = time.perf_counter()
            row: dict[str, Any] = {"run_hash": run_hash, "run_uuid": run_uuid,
                                   **protocol_identity,
                                   "image_id": key[0], "image_sha256": image_row["sha256"],
                                   "image_dimensions": {"width": width, "height": height}, "condition": condition,
                                   "condition_config": _condition_config(condition, canonical, per_image_seed), "status": "error"}
            try:
                params = _condition_config(condition, canonical, per_image_seed)
                params["tavci_run_uuid"] = run_uuid
                pipeline = UnderstandingPipeline(toolbox, UnderstandingConfig(**params))
                result = pipeline.run(image)
                elapsed_ms = (time.perf_counter() - start) * 1000
                candidate = result.candidates.get(result.selected) or result.candidates.get("original")
                selected_claims = candidate.claims if candidate else []
                selected_verdicts = {v.claim.assertion_key: v for v in candidate.verdicts} if candidate else {}
                prediction_claims = []
                for claim in selected_claims:
                    claim_dict = claim.to_dict()
                    claim_id = _stable_claim_id(claim_dict)
                    verdict = selected_verdicts.get(claim.assertion_key)
                    prediction_claims.append({"claim_id": claim_id,
                                              "decision": _decision_for(verdict.to_dict() if verdict else None, condition),
                                              "mentioned": True})
                targets = result.tavci.get("targeted_inspections", [])
                pool = result.tavci.get("eligible_target_pool", [])
                stable_pool = [{**item, "claim_id": _stable_claim_id({"assertion_key": item.get("assertion_key", "")})}
                               for item in pool]
                stable_targets = []
                for target in targets:
                    target_row = dict(target)
                    target_row["claim_id"] = _stable_claim_id({"assertion_key": target.get("assertion_key", "")})
                    result_obj = target_row.get("final_inspection_result") or target_row.get("verdict") or {}
                    target_row["inspection_resolved"] = _target_inspection_resolved(target_row)
                    target_row["unscored_reason"] = "" if target_row["claim_id"] else "missing stable claim ID"
                    stable_targets.append(target_row)
                caption_bank_hash = hashlib.sha256(_json_bytes({k: v.caption for k, v in sorted(result.candidates.items())})).hexdigest()
                pool_hash = hashlib.sha256(_json_bytes(sorted(item.get("assertion_key", "") for item in stable_pool))).hexdigest()
                eligible_claims_content_hash = hashlib.sha256(_json_bytes(sorted(stable_pool,
                    key=lambda item: (str(item.get("claim_id") or ""), str(item.get("assertion_key") or ""), str(item.get("text") or item.get("claim") or ""))))).hexdigest()
                actual_target_records = sum(bool(t.get("inspection_ran")) for t in targets)
                calls = toolbox.usage.calls[before_calls:]
                stages = {}
                purposes = {}
                for call in calls:
                    stages[call.stage] = stages.get(call.stage, 0) + 1
                    p = call.purpose or call.stage
                    purposes[p] = purposes.get(p, 0) + 1
                per_stage_total = sum(stages.values())
                if per_stage_total != len(calls):
                    raise AssertionError("model-call telemetry does not reconcile")
                call_latency = float(sum(call.latency_ms for call in calls))
                regions_delta = toolbox.usage.regions_inspected - before_regions
                usage = {"model_calls": len(calls), "calls_by_stage": stages,
                         "calls_by_purpose": purposes,
                         "global_caption_calls": stages.get("global_understanding", 0),
                         "candidate_caption_calls": sum(n for stage, n in stages.items()
                             if stage.startswith(("candidate_caption:", "detail_caption:"))),
                         "claim_verification_calls": purposes.get("claim_probe", 0),
                         "targeted_inspection_calls": purposes.get("targeted_claim_probe", 0) + purposes.get("targeted_claim_inspection", 0),
                         "open_world_region_calls": purposes.get("open_world_region", 0),
                         "inference_latency_ms": call_latency,
                         "regions_inspected": regions_delta,
                         "any_simulated": any(c.simulated for c in calls),
                         "any_remote": any(c.remote for c in calls)}
                metrics = {**usage, "pipeline_latency_ms": elapsed_ms,
                           "targeted_inspections": actual_target_records,
                           "targeted_inspection_calls": purposes.get("targeted_claim_probe", 0) + purposes.get("targeted_claim_inspection", 0),
                           "claim_verification_calls": purposes.get("claim_probe", 0),
                           "calls_by_stage_for_condition": stages,
                           "condition_specific_additional_calls": sum(n for stage, n in stages.items()
                               if stage.startswith("candidate_caption:") and stage != "candidate_caption:original")
                               + purposes.get("targeted_claim_probe", 0) + purposes.get("targeted_claim_inspection", 0),
                           "calls_beyond_base_budget": max(0, len(calls) - int(canonical["base_call_budget"])),
                           "peak_system_ram_gb": None, "per_process_gpu_memory_gb": None}
                resource = _resource_record(toolbox)
                metrics["peak_system_ram_gb"] = resource["peak_system_ram_gb"]
                metrics["per_process_gpu_memory_gb"] = resource["per_process_gpu_memory_gb"]
                transformations = dict(result.tavci.get("transformations", {}))
                rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
                transformations["original"] = {"id": "original", "type": "identity", "parameters": {},
                    "dimensions": {"width": width, "height": height}, "original_dimensions": {"width": width, "height": height},
                    "source_image_sha256": rgb_hash, "method": "identity; no transformation"}
                occurrences = []
                for item in result.tavci.get("claims", []):
                    occurrence = dict(item)
                    claim_stub = {"assertion_key": occurrence.get("assertion_key"), "text": occurrence.get("claim"),
                                  "kind": occurrence.get("kind")}
                    occurrence["occurrence_id"] = str(occurrence.get("record_id") or hashlib.sha256(
                        f"{key[0]}|{condition}|{occurrence.get('assertion_key')}|{occurrence.get('view')}".encode()).hexdigest()[:20])
                    occurrence["claim_id_stable"] = _stable_claim_id(claim_stub)
                    occurrences.append(occurrence)
                target_selection = {"strategy": params.get("tavci_selector_strategy", "tavci"),
                            **protocol_identity,
                            "algorithm_id": "tavci-claim-priority", "algorithm_version": "1.0.0",
                            "target_claim_limit_k": int(params.get("tavci_targeted_claim_limit", 0)),
                            "maximum_targeted_call_budget": int(result.tavci.get("inspection_accounting", {}).get(
                                "maximum_targeted_call_budget", 0)),
                            "base_call_budget": int(params.get("base_call_budget", 0)),
                            "tavci_candidate_extra_call_budget": int(params.get("tavci_candidate_extra_call_budget", 0)),
                            "enhancement_extra_call_budget": int(params.get("enhancement_extra_call_budget", 0)),
                            "targeted_inspection_budget_start_count": result.tavci.get("inspection_accounting", {}).get("targeted_call_budget_start_count"),
                            "actual_targeted_calls_enforced": result.tavci.get("inspection_accounting", {}).get("actual_targeted_calls", 0),
                            "inspection_accounting": result.tavci.get("inspection_accounting", {}),
                            "original_evidence_context_sha256": result.tavci.get("original_evidence_context_sha256"),
                            "original_evidence_context": result.tavci.get("original_evidence_context"),
                            "random_seed": per_image_seed if params.get("tavci_selector_strategy") == "random" else None,
                            "eligible_pool_sha256": pool_hash, "eligible_claims_content_sha256": eligible_claims_content_hash,
                            "eligible_claims": stable_pool,
                            "selected_claims": stable_targets, "caption_bank_sha256": caption_bank_hash,
                            "actual_targeted_calls": sum(int(t.get("calls_used", 0)) for t in targets),
                            "actual_targeted_latency_ms": round(sum(float(t.get("inspection_latency_ms", 0.0)) for t in targets), 3),
                            "higher_cost_reference": condition == "H"}
                requested_k = int(params.get("tavci_targeted_claim_limit", 0)) if condition in {"E", "F", "G"} else 0
                if condition in {"E", "F", "G"} and len(stable_targets) != requested_k:
                    raise ValueError(f"{condition} selected {len(stable_targets)} targets but the frozen common K is {requested_k}; per-image K shrinking is prohibited")
                row.update({"status": "complete", "raw_captions": {k: v.caption for k, v in result.candidates.items()},
                            "implementation_versions": {"claim_parser": CLAIM_PARSER_VERSION,
                                                         "target_inspection_policy": TARGET_INSPECTION_POLICY_VERSION},
                            "claim_extraction_diagnostics": result.tavci.get("claim_extraction_debug", []),
                            "selected_candidate": result.selected, "candidate_results": {k: v.to_dict() for k, v in result.candidates.items()},
                            "trajectories": result.tavci.get("claim_groups", []),
                            "claim_occurrences": occurrences,
                            "targeted_inspection_choices": targets,
                            "inspection_accounting": result.tavci.get("inspection_accounting", {}),
                            "eligible_target_pool": stable_pool,
                            "target_selection": target_selection,
                            "original_image_evidence": result.ledger,
                            "final_claim_decisions": prediction_claims,
                            "verification": result.verification, "same_generator_is_independent": False,
                            "transformation_provenance": transformations,
                            "model_provenance": result.models, "usage": usage, "metrics": metrics,
                            "resource": resource, "errors": result.notes[before_notes:], "simulated": result.simulated})
                prediction_rows.append({"image_id": key[0], "image_sha256": image_row["sha256"], "condition": condition,
                                        "run_hash": run_hash, "run_uuid": run_uuid, **protocol_identity,
                                        "claims": prediction_claims, "target_selection": target_selection, "metrics": metrics,
                                        })
                for occurrence in row["claim_occurrences"]:
                    occurrence_rows.append({"image_id": key[0], "image_sha256": image_row["sha256"],
                        "occurrence_id": occurrence["occurrence_id"], "claim_id": occurrence["claim_id_stable"],
                        "condition": condition, "view": occurrence.get("view", ""), "claim_text": occurrence.get("claim", ""),
                        "claim_type": occurrence.get("kind", ""), "assertion_key": occurrence.get("assertion_key", ""),
                        "transformation_provenance": json.dumps(row["transformation_provenance"].get(occurrence.get("view"), {}), ensure_ascii=False),
                        "verdict": json.dumps(occurrence.get("verification"), ensure_ascii=False)})
            except Exception as exc:  # per-condition failures are preserved; next condition may proceed
                row.update({"error": f"{type(exc).__name__}: {exc}", "errors": [f"{type(exc).__name__}: {exc}"],
                            "elapsed_ms": (time.perf_counter() - start) * 1000,
                            "usage_delta": len(toolbox.usage.calls) - before_calls,
                            "regions_inspected_delta": toolbox.usage.regions_inspected - before_regions})
            with records_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if row["status"] == "complete":
                done.add(key)
    # Regenerate derived artifacts from all complete durable records so resume is deterministic.
    records = [json.loads(line) for line in records_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    paired_validity = {}
    for image_id in sorted({str(row.get("image_id")) for row in records}):
        strategy_rows = {row.get("condition"): row for row in records
                         if str(row.get("image_id")) == image_id and row.get("condition") in {"E", "F", "G"}}
        pool_rows=[row.get("target_selection",{}).get("eligible_claims",[]) for row in strategy_rows.values()]
        pool_ids=[[str(item.get("claim_id") or "") for item in pool] for pool in pool_rows]
        pool_records_valid=(len(pool_ids)==3 and all(ids and all(ids) and len(ids)==len(set(ids)) for ids in pool_ids))
        valid = (set(strategy_rows) == {"E", "F", "G"} and pool_records_valid and
                 len({row.get("image_sha256") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("caption_bank_sha256") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("eligible_pool_sha256") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("eligible_claims_content_sha256") for row in strategy_rows.values()}) == 1 and
                 bool(next(iter(strategy_rows.values())).get("target_selection", {}).get("eligible_claims_content_sha256")) and
                 len({json.dumps(sorted(row.get("target_selection", {}).get("eligible_claims", []),
                     key=lambda item: (str(item.get("claim_id") or ""), str(item.get("assertion_key") or ""), str(item.get("text") or item.get("claim") or ""))),
                     sort_keys=True, ensure_ascii=False, separators=(",", ":")) for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("target_claim_limit_k") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("maximum_targeted_call_budget") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("base_call_budget") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("tavci_candidate_extra_call_budget") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("enhancement_extra_call_budget") for row in strategy_rows.values()}) == 1 and
                 len({row.get("target_selection", {}).get("original_evidence_context_sha256") for row in strategy_rows.values()}) == 1 and
                 bool(next(iter(strategy_rows.values())).get("target_selection", {}).get("original_evidence_context_sha256")))
        paired_validity[image_id] = valid
        for row in strategy_rows.values():
            row.setdefault("target_selection", {})["efg_paired_pool_valid"] = valid
            row["target_selection"]["efg_pairing_note"] = ("E/F/G share image, caption-bank hash, unique eligible assertion-pool hash, targeted K/call cap, and original-image evidence-context hash."
                if valid else "E/F/G comparison is invalid because image, caption bank, eligible pool, targeted budget, or original-image evidence context differs or is unrecorded.")
    # Persist the compatibility gate as durable run provenance before producing the score files.
    records_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records), encoding="utf-8")
    predictions = []
    csv_rows = []
    for row in records:
        if row.get("status") != "complete":
            continue
        predictions.append({"image_id": row["image_id"], "image_sha256": row.get("image_sha256"),
                            "run_hash": run_hash, "run_uuid": run_uuid,
                            **{key: row.get(key) for key in PROVENANCE_FIELDS},
                            "condition": row["condition"], "claims": row["final_claim_decisions"],
                            "target_selection": row.get("target_selection"),
                            "metrics": row["metrics"]})
        for occurrence in row.get("claim_occurrences", []):
            view = occurrence.get("view", "")
            csv_rows.append({"image_id": row["image_id"], "image_sha256": row["image_sha256"],
                "occurrence_id": occurrence["occurrence_id"],
                "claim_id": occurrence["claim_id_stable"], "condition": row["condition"], "view": view,
                "claim_text": occurrence.get("claim", ""), "claim_type": occurrence.get("kind", ""),
                "assertion_key": occurrence.get("assertion_key", ""),
                "transformation_provenance": json.dumps(row.get("transformation_provenance", {}).get(view, {}), ensure_ascii=False),
                "verdict": json.dumps(occurrence.get("verification"), ensure_ascii=False)})
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as f:
        for row in predictions:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (output / "claim_occurrences.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["image_id", "image_sha256", "occurrence_id", "claim_id", "condition", "view", "claim_text", "claim_type", "assertion_key", "transformation_provenance", "verdict"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    return {"run_hash": run_hash, "run_uuid": run_uuid, "records": len(records), "completed": sum(r.get("status") == "complete" for r in records),
            "failed": sum(r.get("status") != "complete" for r in records), "output_dir": str(output)}


def _model_provenance(config: Mapping[str, Any]) -> dict[str, Any]:
    profile = GGUF_PROFILES["qwen2.5-vl-3b"]
    gguf_dir = Path(config.get("gguf_dir", ROOT / "models" / "gguf"))
    files = {}
    for label, filename in (("model", profile.model_file), ("projector", profile.mmproj_file)):
        path = gguf_dir / filename
        files[label] = {"filename": filename, "exists": path.is_file(), "sha256": _sha256_file(path) if path.is_file() else None}
    return {"catalogue_key": "gguf-qwen2.5-vl-3b", "original_model_id": profile.original_model_id,
            "original_revision": profile.original_revision, "gguf_repo": profile.gguf_repo,
            "gguf_revision": profile.gguf_commit, "quantization": profile.quantization,
            "alias": profile.alias, "files": files,
            "requested_server_settings": {"host": "127.0.0.1", "port": int(config.get("port", 8091)),
                "context_size": int(config.get("context_size", profile.context_size)),
                "gpu_layers": int(config.get("gpu_layers", profile.gpu_layers)),
                "mmproj_offload": bool(config.get("mmproj_offload", profile.mmproj_offload)),
                "parallel": int(config.get("parallel", profile.parallel)),
                "alias": profile.alias,
                "effective_settings_verified": False}}


def _build_local_toolbox(config: Mapping[str, Any]):
    # Registry adapters and Transformers must remain offline for the entire runner.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    model_key = "gguf-qwen2.5-vl-3b"
    base = CATALOG[model_key]
    options = {**base.options, "attach_existing_server": True,
               "gguf_dir": str(Path(config.get("gguf_dir", ROOT / "models" / "gguf")).resolve()),
               "port": int(config.get("port", 8091)), "context_size": int(config.get("context_size", 2048)),
               "gpu_layers": int(config.get("gpu_layers", GGUF_PROFILES["qwen2.5-vl-3b"].gpu_layers)),
               "mmproj_offload": bool(config.get("mmproj_offload", GGUF_PROFILES["qwen2.5-vl-3b"].mmproj_offload)),
               "parallel": int(config.get("parallel", GGUF_PROFILES["qwen2.5-vl-3b"].parallel))}
    spec = replace(base, options=options)
    provider_cfg = dict(config.get("evidence_provider_configuration", {}))
    models = {model_key: spec}
    roles = {"local": model_key, "generator": model_key, "grounder": "", "clip": "", "ocr": "", "verifier": ""}
    provider_status = {}
    from huggingface_hub import snapshot_download
    cache_dir = str(Path(config.get("hf_cache_dir", os.environ.get("EAIC_MODEL_CACHE") or
                                    Path.home() / ".cache" / "huggingface" / "hub")))
    local_specs = {"owlv2": ("owlv2", "grounder"), "clip": ("clip-b32", "clip")}
    for provider_name, (catalog_key, role) in local_specs.items():
        setting = dict(provider_cfg.get(provider_name, {}))
        if not setting.get("enabled", False):
            provider_status[provider_name] = {"status": "disabled", "model_id": CATALOG[catalog_key].model_id}
            continue
        model_spec = CATALOG[catalog_key]
        try:
            snapshot_path = snapshot_download(repo_id=model_spec.model_id, revision=model_spec.revision,
                                              cache_dir=cache_dir, local_files_only=True)
        except Exception as exc:
            provider_status[provider_name] = {"status": "unavailable_local_cache", "model_id": model_spec.model_id,
                                              "reason": str(exc)[:240]}
            continue
        opts = {**model_spec.options, "local_files_only": True, "cache_dir": cache_dir,
                "device": str(setting.get("device", "cpu"))}
        models[catalog_key] = replace(model_spec, options=opts)
        roles[role] = catalog_key
        provider_status[provider_name] = {"status": "cached_local_only", "model_id": model_spec.model_id,
                                          "revision": model_spec.revision,
                                          "resolved_snapshot_revision": Path(snapshot_path).name,
                                          "device": opts["device"]}
    ocr_cfg = dict(provider_cfg.get("ocr", {}))
    if ocr_cfg.get("enabled"):
        dirs = dict(ocr_cfg.get("local_model_dirs", {}))
        if not {"det_model_dir", "rec_model_dir"}.issubset(dirs) or any(
                not str(dirs.get(key, "")).strip() or not Path(dirs[key]).is_dir() or
                not any(item.is_file() for item in Path(dirs[key]).rglob("*"))
                for key in ("det_model_dir", "rec_model_dir")):
            provider_status["ocr"] = {"status": "unavailable_local_cache", "model_id": "PaddleOCR",
                                       "reason": "existing local det_model_dir and rec_model_dir are required"}
        else:
            spec_ocr = replace(CATALOG["paddleocr"], options={"local_files_only": True,
                "local_model_dirs": dirs, "lang": str(ocr_cfg.get("lang", "en"))})
            models["paddleocr"] = spec_ocr
            roles["ocr"] = "paddleocr"
            provider_status["ocr"] = {"status": "configured_local_directories", "model_id": "PaddleOCR",
                                       "local_model_dirs": dirs}
    else:
        provider_status["ocr"] = {"status": "disabled", "model_id": "PaddleOCR"}
    verifier_cfg = dict(provider_cfg.get("distinct_vlm", {}))
    verification_value = config.get("verification")
    verification = (VerificationConfiguration.from_mapping(verification_value)
                    if isinstance(verification_value, Mapping) else None)
    if verification is not None and verifier_cfg.get("enabled"):
        raise ValueError("choose either the versioned verification section or legacy distinct_vlm; both cannot be enabled")
    if verification is not None and verification.enabled:
        if verification.strategy == "self":
            validate_model_pair("self", base)
            provider_status["verification"] = {"status": "self_same_instance", "model_id": base.model_id,
                "revision": base.revision, "registry_key": model_key}
            roles.pop("verifier", None)
        else:
            verifier_key = str(verification.verifier_model_id or "")
            if verifier_key not in CATALOG:
                raise ValueError(f"verification.verifier_model_id {verifier_key!r} is not a registry key")
            verifier_spec = CATALOG[verifier_key]
            validate_model_pair("cross_model", base, verifier_spec)
            if verifier_spec.kind != "hf_local":
                raise ValueError("cross-model verification currently supports only registered local Transformers VLMs")
            try:
                snapshot_path = snapshot_download(repo_id=verifier_spec.model_id, revision=verifier_spec.revision,
                                                  cache_dir=cache_dir, local_files_only=True)
                resolved_snapshot_revision = Path(snapshot_path).name
                resolved_revision = (resolved_snapshot_revision.lower()
                    if len(resolved_snapshot_revision) == 40 and
                    all(char in "0123456789abcdefABCDEF" for char in resolved_snapshot_revision)
                    else verifier_spec.revision)
                models[verifier_key] = replace(verifier_spec,
                    revision=verifier_spec.revision or resolved_revision,
                    options={**verifier_spec.options,
                    "device": str(verifier_cfg.get("device", "cuda")), "local_files_only": True,
                    "cache_dir": cache_dir, "vram_reserve_gb": float(config.get("gpu_memory_reserve_gib", 1.0)),
                    "cpu_ram_reserve_gb": float(config.get("windows_ram_reserve_gib", 3.0)),
                    "resolved_snapshot_revision": resolved_revision})
                roles["verifier"] = verifier_key
                provider_status["verification"] = {"status": "cached_local_only", "strategy": "cross_model",
                    "model_id": verifier_spec.model_id, "registry_key": verifier_key,
                    "revision": verifier_spec.revision, "family": verifier_spec.family,
                    "resolved_snapshot_revision": resolved_snapshot_revision,
                    "device": str(verifier_cfg.get("device", "cuda")),
                    "checkpoint_identity": {"model_id": verifier_spec.model_id,
                                            "revision": verifier_spec.revision or resolved_revision or "unversioned"}}
            except Exception as exc:
                raise RuntimeError(f"cross-model verifier {verifier_key!r} is not installed in the local cache; "
                                   f"no download was attempted: {type(exc).__name__}: {str(exc)[:220]}") from exc
    elif verification is not None:
        provider_status["verification"] = {"status": "disabled"}
        roles.pop("verifier", None)
    elif verifier_cfg.get("enabled"):
        # Compatibility path for historical configs. New prospective configs use
        # the explicit versioned `verification` structure above.
        verifier_key = str(verifier_cfg.get("model", "smolvlm"))
        if verifier_key not in CATALOG or CATALOG[verifier_key].kind != "hf_local":
            raise ValueError("distinct_vlm.model must name a supported local hf_local catalogue key")
        verifier_spec = CATALOG[verifier_key]
        if verifier_spec.family == base.family:
            raise ValueError("distinct VLM verifier must be from a different model family than the Qwen generator")
        try:
            snapshot_path = snapshot_download(repo_id=verifier_spec.model_id, revision=verifier_spec.revision,
                                              cache_dir=cache_dir, local_files_only=True)
            models[verifier_key] = replace(verifier_spec, options={**verifier_spec.options,
                "device": str(verifier_cfg.get("device", "cpu")), "local_files_only": True,
                "cache_dir": cache_dir})
            roles["verifier"] = verifier_key
            provider_status["distinct_vlm"] = {"status": "cached_local_only", "model_id": verifier_spec.model_id,
                "revision": verifier_spec.revision, "family": verifier_spec.family,
                "resolved_snapshot_revision": Path(snapshot_path).name,
                "device": str(verifier_cfg.get("device", "cpu"))}
        except Exception as exc:
            provider_status["distinct_vlm"] = {"status": "unavailable_local_cache", "model_id": verifier_spec.model_id,
                                                "reason": str(exc)[:240]}
    else:
        provider_status["distinct_vlm"] = {"status": "disabled", "model_id": ""}
    policy = str(config.get("evidence_provider_policy", "ranking_only"))
    if policy not in {"ranking_only", "require_local_evidence"}:
        raise ValueError("evidence_provider_policy must be ranking_only or require_local_evidence")
    evidence_ready = any(provider_status[name].get("status") in {"cached_local_only", "configured_local_directories"}
                         for name in provider_status)
    if policy == "require_local_evidence" and not evidence_ready:
        raise RuntimeError("local evidence providers were required but none are available from local weights/directories")
    registry = RegistryConfig(mode="local", roles=roles, models=models,
        manage_memory=bool(verification and verification.enabled and verification.sequential_model_loading),
        verification_strategy=(verification.strategy if verification and verification.enabled else
                               "disabled" if verification is not None else None),
        verifier_model_id=verification.verifier_model_id if verification and verification.enabled else None,
        verification_prompt_version=verification.prompt_version if verification else "original-atomic-claim-verification-v2.0.0",
        sequential_model_loading=verification.sequential_model_loading if verification else False)
    toolbox, report = build_toolbox(registry)
    if toolbox is None or toolbox.generator is None:
        raise RuntimeError("no configured local generator; verify the existing Qwen GGUF llama-server is healthy and uses the expected alias: "
                           + json.dumps(report.to_dict(), ensure_ascii=False))
    if toolbox.generator.remote:
        raise RuntimeError("runner requires a local-only generator")
    role_names = {"owlv2": "grounder", "clip": "clip", "ocr": "ocr", "distinct_vlm": "verifier",
                  "verification": "verifier"}
    for provider_name, role_name in role_names.items():
        role_row = next((r for r in report.roles if r.role == role_name), None)
        provider_enabled = (provider_cfg.get(provider_name, {}).get("enabled") if provider_name != "verification"
                            else bool(verification and verification.enabled))
        if provider_enabled and role_row is not None and not role_row.ready:
            provider_status[provider_name]["status"] = "configured_but_unavailable_or_preflight_refused"
            provider_status[provider_name]["reason"] = role_row.reason
            provider_status[provider_name]["registry_report"] = role_row.to_dict()
    if verification is not None and verification.enabled:
        generation_row = next((r for r in report.roles if r.role in {"generator", "light"}), None)
        verifier_row = (generation_row if verification.strategy == "self" else
                        next((r for r in report.roles if r.role == "verifier"), None))
        provider_status.setdefault("verification", {})["runtime_preflight"] = {
            "strategy": verification.strategy,
            "sequential_model_loading": verification.sequential_model_loading,
            "generator": ({"ready": generation_row.ready, "status": generation_row.status,
                           "hardware": generation_row.hardware} if generation_row else None),
            "verifier": ({"ready": verifier_row.ready, "status": verifier_row.status,
                          "hardware": verifier_row.hardware} if verifier_row else None),
            "minimum_available_ram_gib": 4.0,
            "minimum_free_vram_gib": 2.0,
        }
    role_objects = {"owlv2": toolbox.grounder, "clip": toolbox.clip, "ocr": toolbox.ocr,
                    "distinct_vlm": toolbox.verifier}
    for provider_name, obj in role_objects.items():
        if provider_cfg.get(provider_name, {}).get("enabled") and obj is None:
            provider_status[provider_name]["status"] = "configured_but_unavailable_or_preflight_refused"
            provider_status[provider_name]["registry_report"] = next((r.to_dict() for r in report.roles
                if r.role == {"owlv2": "grounder", "clip": "clip", "ocr": "ocr", "distinct_vlm": "verifier"}[provider_name]), None)
    evidence_ready = any(provider_status[name].get("status") in {"cached_local_only", "configured_local_directories"}
                         for name in provider_status)
    if policy == "require_local_evidence" and not evidence_ready:
        raise RuntimeError("local evidence providers were required but none passed cache and registry preflight")
    # Legacy files preserve their former Qwen self-probe default. New files make
    # self/cross/disabled explicit and never silently substitute another model.
    if verification is None and toolbox.verifier is None:
        # Same-generator Qwen probes remain explicitly non-independent.
        toolbox.verifier = toolbox.generator
    if verification is not None and verification.strategy == "cross_model" and toolbox.verifier is None:
        raise RuntimeError("selected cross-model verifier was not constructed; no self-verification fallback was used")
    toolbox.notes.append("Evidence provider status: " + json.dumps(provider_status, ensure_ascii=False))
    toolbox.notes.append("Evidence mode: " + ("local providers configured; detector/CLIP are not proof" if evidence_ready
                                              else "ranking-only; no independent verifier or local model-free evidence provider available"))
    toolbox._tavci_provider_status = provider_status
    return toolbox, report


def _verification_provenance(config: Mapping[str, Any], toolbox: Any) -> dict[str, Any]:
    raw = config.get("verification")
    if not isinstance(raw, Mapping):
        return {"schema": "legacy_verification_provenance_v1", "strategy": "legacy_config",
                "model_identity": dict(getattr(toolbox.generator, "checkpoint_identity", {}) or {}),
                "note": "Historical configuration did not declare an explicit versioned verification strategy."}
    selected = VerificationConfiguration.from_mapping(raw)
    verifier = toolbox.generator if selected.strategy == "self" else toolbox.verifier
    identity = dict(getattr(verifier, "checkpoint_identity", {}) or {}) if verifier is not None else {}
    if not identity and verifier is not None:
        identity = {"model_id": getattr(verifier, "model_id", ""),
                    "revision": getattr(verifier, "revision", None) or "unversioned",
                    "family": getattr(verifier, "family", ""),
                    "backend": getattr(verifier, "provider", "")}
    prompt_hash = hashlib.sha256(TARGET_INSPECTION_PROMPT.encode("utf-8")).hexdigest()
    provider_status = getattr(toolbox, "_tavci_provider_status", {}).get("verification", {})
    return {"schema": "tavci_verification_provenance_v1", **selected.to_dict(),
            "generation_checkpoint": dict(getattr(toolbox.generator, "checkpoint_identity", {}) or {}),
            "verifier_checkpoint": identity,
            "resolved_snapshot_revision": provider_status.get("resolved_snapshot_revision"),
            "verifier_provider": getattr(verifier, "provider", None) if verifier is not None else None,
            "prompt_sha256": prompt_hash,
            "selection_independent": True,
            "model_predictions_are_human_labels": False,
            "resource_preflight": provider_status}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, help="JSONL manifest with image_id and path fields")
    parser.add_argument("--config", required=True, help="Explicit experiment JSON configuration")
    parser.add_argument("--output", required=True, help="Run output directory")
    parser.add_argument("--resume", action="store_true", help="Resume only a run with matching hashes")
    parser.add_argument("--annotation-protocol", default=str(ROOT / "research/protocol/TAVCI_CLAIM_ANNOTATION_PROTOCOL_v1.3.0.json"),
                        help="Canonical annotation protocol JSON; exact bytes are hashed into the run")
    parser.add_argument("--annotation-template", default=str(ROOT / "docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv"),
                        help="Annotation CSV template; exact bytes are hashed into the run")
    parser.add_argument("--annotation-guide", default=str(ROOT / "docs/TAVCI_ANNOTATION_GUIDE_v1.3.0.md"),
                        help="Blinded annotation guide; exact bytes are hashed into the run")
    parser.add_argument("--analysis-plan", default=str(ROOT / "research/protocol/TAVCI_STATISTICAL_ANALYSIS_PLAN_v1.0.0.json"),
                        help="Statistical analysis plan; exact bytes are hashed into the run")
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if isinstance(config.get("verification"), Mapping):
        verification = VerificationConfiguration.from_mapping(config["verification"])
        if verification.enabled:
            generation_spec = CATALOG["gguf-qwen2.5-vl-3b"]
            if verification.strategy == "self":
                if not generation_spec.verification_supported:
                    raise ValueError("configured generation model has no supported image-claim verification path")
            else:
                if verification.verifier_model_id not in CATALOG:
                    raise ValueError("verification.verifier_model_id must be a known model-registry key")
                validate_model_pair("cross_model", generation_spec, CATALOG[verification.verifier_model_id])
    config.setdefault("evidence_provider_policy", "ranking_only")
    config.setdefault("selector_algorithm_id", SELECTOR_ALGORITHM_ID)
    config.setdefault("selector_algorithm_version", SELECTOR_ALGORITHM_VERSION)
    config.setdefault("selector_weights", dict(DEFAULT_SELECTOR_WEIGHTS))
    config.setdefault("uncertainty_selector_weights", dict(DEFAULT_UNCERTAINTY_WEIGHTS))
    config.setdefault("random_seed", 17)
    config.setdefault("targeted_inspection_call_budget", int(config.get("tavci_extra_call_budget", 0)))
    config.setdefault("tavci_candidate_extra_call_budget", 0)
    config["minimum_free_vram_gib"] = max(2.0, float(config.get("minimum_free_vram_gib", 2.0)))
    config.setdefault("evidence_provider_configuration", {
        "owlv2": {"enabled": False, "device": "cpu", "estimated_host_ram_gib": 1.2, "estimated_gpu_vram_gib": 1.2},
        "clip": {"enabled": False, "device": "cpu", "estimated_host_ram_gib": 0.7, "estimated_gpu_vram_gib": 0.7},
        "ocr": {"enabled": False, "local_model_dirs": {}, "estimated_host_ram_gib": 0.8, "estimated_gpu_vram_gib": 0.0},
        "distinct_vlm": {"enabled": False, "model": "smolvlm", "device": "cpu", "estimated_host_ram_gib": 1.5, "estimated_gpu_vram_gib": 2.0}})
    for required in ("base_call_budget", "targeted_claim_limit", "transformations"):
        if required not in config:
            raise ValueError(f"experiment config requires {required!r}")
    if int(config["base_call_budget"]) < 1 or int(config["targeted_claim_limit"]) < 0:
        raise ValueError("base_call_budget must be >= 1 and targeted_claim_limit >= 0")
    if not isinstance(config["transformations"], list):
        raise ValueError("transformations must be a JSON array")
    image_records = read_image_manifest(args.images)
    _enforce_image_limit(image_records, config)
    snapshot = local_resource_snapshot()
    _preflight(snapshot, config)
    toolbox, report = _build_local_toolbox(config)
    cuda_runtime_evidence = _validate_cuda_server_runtime(snapshot, config, toolbox.generator)
    config["cuda_runtime_evidence"] = cuda_runtime_evidence
    config["evidence_provider_status"] = getattr(toolbox, "_tavci_provider_status", {})
    config["software_versions"] = _software_versions()
    provenance = _model_provenance(config)
    if not all(item["exists"] for item in provenance["files"].values()):
        raise RuntimeError("local Qwen GGUF and projector files must already exist; runner never downloads them")
    config = {**config, "model_provenance": provenance,
              "registry_report": report.to_dict(), "image_manifest_sha256": hashlib.sha256(
                  _json_bytes([{k: v for k, v in r.items() if k != "path"} for r in image_records])).hexdigest(),
              "image_preprocessing": f"{INFERENCE_IMAGE_PREPROCESSING_POLICY}; shared src.vision_types.prepare_inference_image_rgb",
              "provider": "local",
              "decoding": {"temperature": 0.0, "max_tokens": 300},
              "base_prompt_sha256": hashlib.sha256(str(config.get("prompt", GLOBAL_PROMPT)).encode("utf-8")).hexdigest()}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "preflight.json").write_text(json.dumps({"resource_snapshot": snapshot,
        "ram_policy": _ram_policy(config), "cuda_runtime_evidence": cuda_runtime_evidence,
        "registry_report": report.to_dict(), "passed": True}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    model_identity = {"provider": toolbox.generator.provider, "model_id": toolbox.generator.model_id,
                      "family": toolbox.generator.family}
    config["configuration_source"] = {"path": str(Path(args.config).resolve()),
        "sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest()}
    source_paths=set()
    for base in (ROOT/"src",ROOT/"scripts",ROOT/"pages"):
        if base.is_dir():
            source_paths.update(path for path in base.rglob("*.py")
                if not any(part in {"__pycache__",".pytest_cache",".venv"} for part in path.parts))
    source_paths.update(path for path in ROOT.glob("*.py") if path.is_file())
    config["software_source_sha256_manifest"]={path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source_paths)}
    configuration_hashes={path.relative_to(ROOT).as_posix():hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT/"configs").rglob("*.json")) if path.is_file()}
    try:
        effective_config_rel=Path(args.config).resolve().relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("experiment configuration must reside inside the canonical project root for reproducible freezing") from exc
    configuration_hashes[effective_config_rel]=config["configuration_source"]["sha256"]
    config["software_configuration_sha256_manifest"]=configuration_hashes
    dependency_inputs = {}
    for rel in ("requirements.txt", "requirements/lock-tested-sandbox.txt", "config.py",
                "src/model_registry.py", "src/llama_cpp_backend.py",
                "src/llama_runtime_attestation.py", "src/llama_runtime_evidence.py"):
        candidate = ROOT / rel
        if not candidate.is_file():
            raise FileNotFoundError(f"required reproducibility dependency input is missing: {candidate}")
        dependency_inputs[rel] = hashlib.sha256(candidate.read_bytes()).hexdigest()
    config["software_dependency_inputs"] = dependency_inputs
    protocol_provenance = load_protocol_provenance(args.annotation_protocol, args.annotation_template,
        args.annotation_guide, args.analysis_plan)
    runtime_provenance = collect_runtime_provenance(backend_description=toolbox.generator.describe(),
        cuda_runtime_evidence=cuda_runtime_evidence, resource_snapshot=snapshot,
        gpu_identity=nvidia_smi_identity())
    runtime_issues = validate_runtime_provenance(runtime_provenance)
    if runtime_issues:
        raise RuntimeError("runtime provenance validation failed: " + "; ".join(runtime_issues))
    run_hash = _run_hash(config, str(config.get("prompt", GLOBAL_PROMPT)), model_identity, image_records,
                         protocol_provenance=protocol_provenance, runtime_provenance=runtime_provenance)
    result = run_conditions(image_records, config, output, toolbox, run_hash=run_hash, resume=args.resume,
                           protocol_provenance=protocol_provenance, runtime_provenance=runtime_provenance)
    print(json.dumps(result, indent=2))
    return 0 if result["failed"] == 0 else 2


def _software_versions() -> dict[str, str | None]:
    import importlib.metadata
    versions = {"python": sys.version.split()[0]}
    for package in ("torch", "transformers", "huggingface-hub", "opencv-python", "Pillow"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


if __name__ == "__main__":
    raise SystemExit(main())
