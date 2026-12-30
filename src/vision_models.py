"""Common interface and adapters for vision-language models (VLMs).

Every model - the BLIP baseline, a local open-weight VLM, or a hosted API - is a
:class:`VisionLanguageModel`, so the pipeline never needs to know which one it is using.
Hosted adapters are legacy code; the active model registry rejects hosted model specs.

Adapters
--------
* :class:`BlipVLM`               - the original BLIP captioner (caption only, no instructions).
* :class:`HFLocalVLM`            - any ``AutoModelForImageTextToText`` checkpoint (Qwen-VL, InternVL,
                                   Gemma, SmolVLM, ...), lazy loading, optional 4/8-bit quantization,
                                   CPU fallback, explicit ``unload()``.
* :class:`OpenAICompatibleVLM`   - ``/chat/completions`` servers: OpenAI, OpenRouter, and *local* servers
                                   (vLLM, Ollama, LM Studio, llama.cpp) - a localhost URL is NOT remote.
* :class:`AnthropicVLM`          - Anthropic Messages API.
* :class:`GeminiVLM`             - Google Gemini ``generateContent`` API.

Safety / honesty rules implemented here
---------------------------------------
* API keys are read from environment variables only; they are never stored, logged or printed.
* Remote adapters call ``ConsentPolicy.require`` immediately before any transmission, so
  an image cannot leave the machine without explicit consent (see ``src/privacy.py``).
* Nothing here fabricates output: failures raise typed errors (``VLMUnavailable``, ``VLMAuthError``,
  ``VLMRateLimit``, ``UnsupportedTask``); there is no silent fallback to mock predictions.
* No network access or weight download happens at import or construction time - only on first use.
"""
from __future__ import annotations

import base64
import json
import os
import random
import re
import threading
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from PIL import Image

from config import MODEL_CACHE_DIR
from .privacy import ConsentPolicy, encode_for_upload, get_policy
from .vision_types import (UnsupportedTask, VLMAuthError, VLMError, VLMRateLimit, VLMResponse,
                           VLMUnavailable, short)

CAPS_ALL: FrozenSet[str] = frozenset({"caption", "vqa", "json", "multi_image", "ocr", "grounding"})
CAPS_STD: FrozenSet[str] = frozenset({"caption", "vqa", "json", "multi_image", "ocr"})

_HF_LOAD_LOCK = threading.RLock()


@contextmanager
def _serialized_hf_weight_loading():
    """Disable Transformers' async tensor prefetch while a checkpoint is loading."""
    with _HF_LOAD_LOCK:
        old = os.environ.get("HF_DEACTIVATE_ASYNC_LOAD")
        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        try:
            yield
        finally:
            if old is None:
                os.environ.pop("HF_DEACTIVATE_ASYNC_LOAD", None)
            else:
                os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = old


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def infer_family(model_id: str, provider: str = "") -> str:
    """Coarse training-lineage label used to decide evidence independence.

    Two models of the same family count as ONE evidence source (they likely share data and
    failure modes). This is a heuristic; override ``family=`` explicitly when you know better.
    """
    s = f"{model_id} {provider}".lower()
    for needle, fam in (("qwen", "qwen"), ("internvl", "internvl"), ("claude", "anthropic"),
                        ("gemini", "google"), ("gemma", "google"), ("paligemma", "google"),
                        ("gpt", "openai"), ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
                        ("llava", "llava"), ("blip", "blip"), ("florence", "florence"),
                        ("idefics", "huggingface"), ("smolvlm", "huggingface"), ("llama", "meta"),
                        ("pixtral", "mistral"), ("mistral", "mistral"), ("minicpm", "minicpm"),
                        ("molmo", "molmo"), ("glm", "glm"), ("grok", "xai")):
        if needle in s:
            return fam
    return provider.lower() or "unknown"


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S | re.I)


def extract_json(text: str) -> Optional[Any]:
    """Parse JSON from a model reply: plain, fenced, or embedded in prose. ``None`` if impossible."""
    if not text:
        return None
    cands: List[str] = [text.strip()]
    cands += [m.strip() for m in _JSON_FENCE.findall(text)]
    for opener, closer in (("{", "}"), ("[", "]")):
        i, j = text.find(opener), text.rfind(closer)
        if 0 <= i < j:
            cands.append(text[i:j + 1])
    for c in cands:
        try:
            return json.loads(c)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def is_local_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "0.0.0.0", "host.docker.internal") or \
        host.startswith("192.168.") or host.startswith("10.") or host.endswith(".local")


def resolve_cached_hf_snapshot(model_id: str, *, cache_dir: Optional[str] = None,
                               revision: Optional[str] = None) -> str:
    """Resolve a Hugging Face snapshot from disk only; never downloads weights.

    If Hub metadata files are absent, use only the exact pinned/ref snapshot
    directory and leave operational-file validation to the caller.
    """
    if os.path.isdir(model_id):
        return os.path.abspath(model_id)
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=model_id, revision=revision, cache_dir=cache_dir,
                                 local_files_only=True)
    except Exception as exc:
        try:
            from huggingface_hub.constants import HF_HUB_CACHE
            root = os.path.expanduser(cache_dir) if cache_dir else HF_HUB_CACHE
            repo = os.path.join(root, "models--" + model_id.replace("/", "--"))
            snapshots = os.path.join(repo, "snapshots")
            commit = revision.lower() if revision and re.fullmatch(r"[0-9a-fA-F]{40}", revision) else ""
            if not commit:
                ref = os.path.join(repo, "refs", revision or "main")
                try:
                    with open(ref, "r", encoding="utf-8") as stream:
                        value = stream.read(100).strip()
                except OSError:
                    value = ""
                if re.fullmatch(r"[0-9a-fA-F]{40}", value):
                    commit = value.lower()
                elif revision is None and os.path.isdir(snapshots):
                    candidates = [name.lower() for name in os.listdir(snapshots)
                                  if re.fullmatch(r"[0-9a-fA-F]{40}", name)
                                  and os.path.isdir(os.path.join(snapshots, name))]
                    if len(candidates) == 1:
                        commit = candidates[0]
            local = os.path.join(snapshots, commit) if commit else ""
            if local and os.path.isdir(local):
                return os.path.abspath(local)
        except Exception:
            pass
        raise VLMUnavailable(f"local model files for '{model_id}' are not cached: {short(str(exc), 220)}") from exc


@dataclass
class Pricing:
    """USD per million tokens. ``None`` fields mean 'price not configured' (cost reported as unknown)."""
    input_per_mtok: Optional[float] = None
    output_per_mtok: Optional[float] = None

    def cost(self, in_tok: Optional[int], out_tok: Optional[int]) -> Optional[float]:
        if self.input_per_mtok is None or self.output_per_mtok is None or in_tok is None or out_tok is None:
            return None
        return (in_tok * self.input_per_mtok + out_tok * self.output_per_mtok) / 1e6


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class VisionLanguageModel(ABC):
    provider: str = "base"
    model_id: str = "base"
    family: str = ""
    remote: bool = False
    simulated: bool = False
    local: bool = False                    # True: weights live in this process and are subject to the residency manager
    capabilities: FrozenSet[str] = CAPS_STD

    def unload(self) -> None:
        """Release local weights (no-op for hosted/scripted models)."""

    def estimate_vram_gb(self) -> Optional[float]:
        return None

    def available(self) -> Tuple[bool, str]:
        """Cheap readiness check (no downloads, no network). Returns ``(ok, reason_if_not)``."""
        return True, ""

    @abstractmethod
    def _generate(self, images: Sequence[Image.Image], prompt: str, system: Optional[str],
                  max_tokens: int, json_mode: bool, temperature: Optional[float]) -> VLMResponse:
        ...

    def generate(self, images: Sequence[Image.Image], prompt: str, *, system: Optional[str] = None,
                 max_tokens: int = 1024, json_mode: bool = False, temperature: Optional[float] = None,
                 purpose: str = "") -> VLMResponse:
        ok, why = self.available()
        if not ok:
            raise VLMUnavailable(why)
        t0 = time.perf_counter()
        self._purpose = purpose                      # shown in the egress log of remote adapters
        resp = self._generate(list(images), prompt, system, max_tokens, json_mode, temperature)
        resp.latency_ms = resp.latency_ms or (time.perf_counter() - t0) * 1000.0
        resp.family = resp.family or self.family or infer_family(self.model_id, self.provider)
        resp.simulated = resp.simulated or self.simulated
        resp.remote = resp.remote or self.remote
        return resp

    def ask(self, image: Image.Image, question: str, **kw: Any) -> VLMResponse:
        return self.generate([image], question, **kw)

    def unload(self) -> None:  # pragma: no cover - overridden where relevant
        pass

    def describe(self) -> Dict[str, Any]:
        result = {"provider": self.provider, "model_id": self.model_id,
                  "family": self.family or infer_family(self.model_id, self.provider),
                  "remote": self.remote, "simulated": self.simulated,
                  "capabilities": sorted(self.capabilities)}
        for name in ("registry_key", "revision", "quantization", "checkpoint_identity"):
            value = getattr(self, name, None)
            if value not in (None, ""):
                result[name] = value
        return result


# --------------------------------------------------------------------------- #
# BLIP baseline
# --------------------------------------------------------------------------- #
class BlipVLM(VisionLanguageModel):
    """The original BLIP captioner behind the common interface (captions only)."""
    provider = "local-hf"
    local = True
    capabilities = frozenset({"caption"})

    def estimate_vram_gb(self) -> Optional[float]:
        return 1.5                                           # BLIP-base (~0.25B params, fp32) + overhead; an estimate

    def unload(self) -> None:
        if hasattr(self._cap, "unload"):
            self._cap.unload()

    def __init__(self, captioner: Any = None, device: Optional[str] = None,
                 local_files_only: bool = True) -> None:
        from .caption_generator import get_captioner
        self._cap = captioner or get_captioner("blip", device=device, local_files_only=local_files_only)
        self.model_id = getattr(self._cap, "name", "Salesforce/blip-image-captioning-base")
        self.family = "blip"

    def available(self) -> Tuple[bool, str]:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as exc:
            return False, f"torch/transformers not importable: {exc}"
        return True, ""

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        if not images:
            raise UnsupportedTask("BLIP needs an image")
        if json_mode:
            raise UnsupportedTask("BLIP cannot follow instructions or return structured JSON; it only captions.")
        from .caption_generator import ModelLoadError
        try:
            r = self._cap.caption(images[0])
        except ModelLoadError as exc:
            raise VLMUnavailable(str(exc)) from exc
        return VLMResponse(text=r.text, model_id=self.model_id, provider=self.provider,
                           latency_ms=r.time_ms, family="blip")


# --------------------------------------------------------------------------- #
# Local open-weight VLM (transformers)
# --------------------------------------------------------------------------- #
class HFLocalVLM(VisionLanguageModel):
    """Instruction-following VLM loaded through transformers (Qwen2.5-VL, LLaVA, SmolVLM, ...).

    Loading (matches the model card's route on the installed transformers):
      * model class: ``AutoModelForImageTextToText`` -> ``AutoModelForMultimodalLM`` -> ``AutoModelForVision2Seq`` (first that maps the
        architecture; the chosen class is reported in ``load_info``);
      * processor: ``AutoProcessor`` with ``min_pixels`` / ``max_pixels`` (the card's resolution budget);
      * input: ``processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)`` then
        ``processor(text=[...], images=[PIL...])`` (the card's route, without the optional ``qwen_vl_utils``), falling back to the
        single-call ``tokenize=True`` route for processors that need it.

    Memory behaviour (see ``src/gpu_memory.py``):
      * ``quantization`` in ``None | "4bit" | "8bit"``. If it is requested and unavailable (no CUDA, no bitsandbytes/accelerate) the
        load FAILS with :class:`QuantizationUnavailable` and the reason, unless ``require_quantization=False`` was set explicitly, in which
        case the fallback is recorded in ``load_info['quantization_effective']`` and ``quant_note``.
      * on CUDA the whole model is placed on device 0 (``device_map={"": 0}``): no silent CPU offload.
      * ``estimate_vram_gb()`` lets the residency manager refuse a load that cannot fit *before* any weights are read.
      * ``unload()`` drops every reference, collects garbage and empties the CUDA cache.
    ``trust_remote_code`` is off by default.
    """
    provider = "local-hf"
    local = True
    capabilities = CAPS_STD
    MODEL_CLASS_ORDER = ("AutoModelForImageTextToText", "AutoModelForMultimodalLM", "AutoModelForVision2Seq")
    BNB_QUANTIZABLE_MODEL_TYPES = {"qwen2_5_vl", "qwen2_vl", "llava", "llava_next", "idefics3"}

    def __init__(self, model_id: str, device: Optional[str] = None, dtype: str = "auto",
                 quantization: Optional[str] = None, max_pixels: Optional[int] = None,
                 min_pixels: Optional[int] = None, trust_remote_code: bool = False,
                 cache_dir: Optional[str] = MODEL_CACHE_DIR, family: Optional[str] = None,
                 model: Any = None, processor: Any = None, grounding: bool = False,
                 require_quantization: bool = True, params_b: Optional[float] = None,
                 attn_implementation: Optional[str] = None, cpu_offload: bool = False,
                 cpu_ram_reserve_gb: float = 3.0, offload_folder: Optional[str] = None,
                 vram_reserve_gb: float = 1.0, revision: Optional[str] = None,
                 local_files_only: bool = False) -> None:
        if quantization not in (None, "4bit", "8bit"):
            raise ValueError("quantization must be None, '4bit' or '8bit'")
        self.model_id = model_id
        self.revision = revision
        self.local_files_only = bool(local_files_only)
        self.family = family or infer_family(model_id, "local-hf")
        self.device_req = device
        self._device_override: Optional[str] = None
        self.dtype_req = dtype
        self.quantization = quantization
        self.require_quantization = require_quantization
        self.params_b = params_b
        self.attn_implementation = attn_implementation
        self.cpu_offload = bool(cpu_offload)
        self.cpu_ram_reserve_gb = max(0.0, float(cpu_ram_reserve_gb))
        self.offload_folder = offload_folder
        self.vram_reserve_gb = max(0.0, float(vram_reserve_gb))
        self.max_pixels, self.min_pixels = max_pixels, min_pixels
        self.trust_remote_code = trust_remote_code
        self.cache_dir = cache_dir
        self._model, self._processor = model, processor
        self.quant_note = ""
        self.load_info: Dict[str, Any] = {}
        self.load_status = "not_loaded"
        if grounding:
            self.capabilities = CAPS_ALL

    # -- readiness / placement ------------------------------------------------ #
    def available(self) -> Tuple[bool, str]:
        if self._model is not None and self._processor is not None:
            return True, ""
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except Exception as exc:
            return False, f"local VLM needs torch + a recent transformers: {exc}"
        return True, ""

    @property
    def device(self) -> str:
        from .caption_generator import detect_device
        return self._device_override or self.device_req or detect_device()

    @property
    def device_hint(self) -> str:
        return "cuda" if self.device == "cuda" else "cpu"

    @device_hint.setter
    def device_hint(self, value: str) -> None:           # set by the residency manager for a policy-approved CPU placement
        self._device_override = value

    def estimate_vram_gb(self) -> Optional[float]:
        from .gpu_memory import estimate_vram_gb, params_from_id
        p = self.params_b if self.params_b is not None else params_from_id(self.model_id)
        dt = ("fp32" if self.device != "cuda" and self.dtype_req == "auto" else
              {"bf16": "bf16", "fp16": "fp16", "fp32": "fp32"}.get(self.dtype_req, "bf16"))
        return estimate_vram_gb(p, dt, self.quantization)

    # -- loading ------------------------------------------------------------- #
    def _quant_config(self, torch: Any, model_type: str = "") -> Optional[Any]:
        """BitsAndBytesConfig, or raise/record why quantization is unavailable. Never degrades silently."""
        from .gpu_memory import QuantizationUnavailable
        problems: List[str] = []
        if model_type and model_type not in self.BNB_QUANTIZABLE_MODEL_TYPES:
            problems.append(f"model architecture '{model_type}' is not in the tested Transformers/bitsandbytes compatibility set")
        if self.device != "cuda":
            problems.append("no CUDA device is being used (bitsandbytes quantization needs an NVIDIA GPU)")
        try:
            import bitsandbytes  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            problems.append(f"bitsandbytes cannot be imported ({type(exc).__name__}: {short(str(exc), 120)}); pip install bitsandbytes")
        try:
            import accelerate  # noqa: F401
        except Exception:  # noqa: BLE001
            problems.append("accelerate is not installed; pip install accelerate")
        cfg = None
        if not problems:
            from transformers import BitsAndBytesConfig
            cfg = (BitsAndBytesConfig(load_in_8bit=True) if self.quantization == "8bit" else
                   BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.bfloat16 if self._bf16_ok(torch) else torch.float16))
        if problems:
            msg = f"{self.quantization} quantization was requested for '{self.model_id}' but is unavailable: " + "; ".join(problems)
            if self.require_quantization:
                raise QuantizationUnavailable(msg + ". Refusing to load the full-precision model silently "
                                              "(pass require_quantization=False / EAIC_QUANT_STRICT=0 to allow that explicitly).")
            self.quant_note = msg + " -> loaded UNQUANTIZED because quantization was optional"
        return cfg

    @staticmethod
    def _bf16_ok(torch: Any) -> bool:
        try:
            return bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            return False

    def _resolve_model_class(self) -> Tuple[Any, str, Any]:
        import transformers
        last: Optional[BaseException] = None
        for name in self.MODEL_CLASS_ORDER:
            cls = getattr(transformers, name, None)
            if cls is None:
                continue
            try:
                from transformers import AutoConfig
                cfg = AutoConfig.from_pretrained(self.model_id, cache_dir=self.cache_dir, trust_remote_code=self.trust_remote_code,
                                                 local_files_only=self.local_files_only,
                                                 **({"revision": self.revision} if self.revision else {}))
                mapping = getattr(cls, "_model_mapping", None)
                if mapping is not None and type(cfg) not in mapping:
                    last = KeyError(f"{name} has no mapping for {type(cfg).__name__}")
                    continue
                return cls, name, cfg
            except Exception as exc:  # noqa: BLE001
                last = exc
                break
        raise VLMUnavailable(f"no transformers auto-class maps '{self.model_id}' ({short(str(last), 200)})")

    def _apply_pixel_budget(self) -> None:
        """Set the card's min/max pixel budget on the image processor (version-aware; avoids the deprecated call-time kwargs)."""
        if not (self.max_pixels or self.min_pixels):
            return
        ip = getattr(self._processor, "image_processor", None)
        if ip is None:
            return
        size = dict(getattr(ip, "size", None) or {})
        if "longest_edge" in size or "shortest_edge" in size:           # transformers >= 4.5x / 5.x Qwen-VL processors
            if self.max_pixels:
                size["longest_edge"] = int(self.max_pixels)
            if self.min_pixels:
                size["shortest_edge"] = int(self.min_pixels)
        else:
            if self.max_pixels:
                size["max_pixels"] = int(self.max_pixels)
            if self.min_pixels:
                size["min_pixels"] = int(self.min_pixels)
        try:
            ip.size = size
        except Exception:  # noqa: BLE001
            pass
        if self.max_pixels and hasattr(ip, "max_pixels"):
            ip.max_pixels = int(self.max_pixels)
        if self.min_pixels and hasattr(ip, "min_pixels"):
            ip.min_pixels = int(self.min_pixels)

    def _load(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        import torch
        from .gpu_memory import MemoryPolicyError, process_ram_bytes, gb, estimate_streaming_load_peak_ram_gb
        t0 = time.perf_counter()
        self.load_status = "loading"
        use_cuda = self.device == "cuda"
        bf16 = self._bf16_ok(torch)
        dtype = {"auto": (torch.bfloat16 if bf16 else torch.float16) if use_cuda else torch.float32, "bf16": torch.bfloat16,
                 "fp16": torch.float16, "fp32": torch.float32}[self.dtype_req if self.dtype_req in ("auto", "bf16", "fp16", "fp32") else "auto"]
        kwargs: Dict[str, Any] = {"cache_dir": self.cache_dir, "trust_remote_code": self.trust_remote_code,
                                  "local_files_only": self.local_files_only,
                                  "use_safetensors": True, "weights_only": True,
                                  "low_cpu_mem_usage": True, "disable_mmap": False}
        self.quant_note = ""
        # Resolve the model architecture before constructing a quantizer. This
        # makes compatibility checks explicit and avoids creating a config for
        # an unknown model family only to replace it later.
        qcfg = None
        if use_cuda and self.cpu_offload:
            from .gpu_memory import process_ram_bytes, gb
            avail_vram = torch.cuda.mem_get_info(0)[0] / 1024 ** 3
            usable_vram = max(0.0, avail_vram - self.vram_reserve_gb)
            _, avail_ram = process_ram_bytes()
            if avail_ram is None:
                raise VLMUnavailable("CPU offload was requested but available system RAM could not be measured; refusing an unbounded offload.")
            usable_ram = max(0.0, gb(avail_ram) - self.cpu_ram_reserve_gb)
            if usable_ram <= 0:
                raise VLMUnavailable(f"CPU offload needs available RAM above the {self.cpu_ram_reserve_gb:.1f} GB reserve; "
                                     f"currently {gb(avail_ram):.2f} GB is available.")
            kwargs["device_map"] = "auto"
            kwargs["max_memory"] = {0: f"{usable_vram:.2f}GiB", "cpu": f"{usable_ram:.2f}GiB"}
            kwargs["offload_folder"] = self.offload_folder or os.path.join(self.cache_dir or os.path.expanduser("~/.cache"), "eaic_offload")
            kwargs["offload_state_dict"] = True
        elif use_cuda:
            kwargs["device_map"] = {"": 0}                                       # explicit whole-model GPU placement
        if self.attn_implementation:
            kwargs["attn_implementation"] = self.attn_implementation
        proc_kwargs: Dict[str, Any] = {"cache_dir": self.cache_dir, "trust_remote_code": self.trust_remote_code,
                                       "local_files_only": self.local_files_only}
        if self.revision:
            proc_kwargs["revision"] = self.revision
        kwargs["revision"] = self.revision if self.revision else kwargs.get("revision", "main")
        rss_before, ram_available_before = process_ram_bytes()
        try:
            cls, cls_name, model_config = self._resolve_model_class()
            model_type = str(getattr(model_config, "model_type", ""))
            qcfg = self._quant_config(torch, model_type) if self.quantization else None
            if qcfg is not None:
                kwargs["quantization_config"] = qcfg
            if use_cuda and not self.cpu_offload:
                kwargs["device_map"] = {"": 0}
            from transformers import AutoProcessor
            self._processor = AutoProcessor.from_pretrained(self.model_id, **proc_kwargs)
            self._apply_pixel_budget()
            with _serialized_hf_weight_loading():
                try:
                    model = cls.from_pretrained(self.model_id, dtype=dtype, **kwargs)
                except TypeError:       # Transformers 4.x spells dtype torch_dtype
                    model = cls.from_pretrained(self.model_id, torch_dtype=dtype, **kwargs)
            self._model = model.eval()
        except MemoryPolicyError:
            self._model = self._processor = None
            self.load_status = "load_failed"
            raise
        except Exception as exc:
            self._model = self._processor = None
            self.load_status = "load_failed"
            self._free()
            if "out of memory" in str(exc).lower():
                raise                                  # let the residency manager convert it to CudaOOM
            raise VLMUnavailable(
                f"Could not load local model '{self.model_id}': {short(str(exc), 400)}\n"
                "Check that the weights are downloaded/cached (huggingface.co reachable or HF_HOME populated), "
                "that you have enough memory (try quantization='4bit' on a GPU or a smaller model), and that your "
                "transformers version supports this architecture.") from exc
        import transformers
        quantized_modules: Dict[str, int] = {"language": 0, "vision": 0, "other": 0}
        quantized_linear_layers = 0
        if qcfg is not None:
            try:
                from bitsandbytes.nn import Linear4bit, Linear8bitLt
                quant_cls = Linear4bit if self.quantization == "4bit" else Linear8bitLt
                for name, module in self._model.named_modules():
                    if isinstance(module, quant_cls):
                        quantized_linear_layers += 1
                        component = "vision" if any(k in name.lower() for k in ("visual", "vision", "image_tower")) else \
                                    "language" if any(k in name.lower() for k in ("language", "decoder", "transformer", "layers")) else "other"
                        quantized_modules[component] += 1
            except (ImportError, AttributeError):
                quantized_linear_layers = 0
            if quantized_linear_layers == 0:
                self.unload()
                self.load_status = "load_failed"
                raise VLMUnavailable(f"{self.quantization} was requested, but the loaded '{self.model_id}' contains no verified bitsandbytes quantized linear layers.")
        quant_config_record = None
        if qcfg is not None:
            quant_config_record = ({"format": "NF4", "bits": 4, "double_quantization": True,
                                   "compute_dtype": str(qcfg.bnb_4bit_compute_dtype).replace("torch.", ""),
                                   "quantized_linear_layers": quantized_linear_layers,
                                   "quantized_layers_by_component": quantized_modules,
                                   "quantized_model_flag": bool(getattr(self._model, "is_loaded_in_4bit", False))}
                                  if self.quantization == "4bit" else
                                  {"format": "bitsandbytes int8", "bits": 8,
                                   "quantized_linear_layers": quantized_linear_layers,
                                   "quantized_layers_by_component": quantized_modules})
        rss_after, ram_available_after = process_ram_bytes()
        self.load_status = "loaded"
        resolved_revision = getattr(getattr(self._model, "config", None), "_commit_hash", None)
        self.load_info = {"model_id": self.model_id, "revision": resolved_revision,
                          "revision_requested": self.revision or "main", "revision_resolved": resolved_revision,
                          "model_class": cls_name, "class": type(self._model).__name__,
                          "device": self.device, "dtype": str(dtype).replace("torch.", ""),
                          "quantization_requested": self.quantization,
                          "quantization_effective": quant_config_record,
                          "quant_note": self.quant_note, "attn_implementation": getattr(self._model.config, "_attn_implementation", None),
                          "model_type": model_type, "device_map": getattr(self._model, "hf_device_map", None),
                          "cpu_offload": self.cpu_offload,
                          "transformers": transformers.__version__, "torch": torch.__version__,
                          "min_pixels": self.min_pixels, "max_pixels": self.max_pixels,
                          "loading_strategy": "safetensors + meta initialization + serialized tensor loading",
                          "loading_flags": {"use_safetensors": True, "weights_only": True,
                                            "low_cpu_mem_usage": True, "disable_mmap": False},
                          "estimated_load_peak_ram_gb": estimate_streaming_load_peak_ram_gb(self.model_id),
                          "process_rss_before_load_gb": gb(rss_before),
                          "system_ram_available_before_load_gb": gb(ram_available_before),
                          "process_rss_after_load_gb": gb(rss_after),
                          "system_ram_available_after_load_gb": gb(ram_available_after),
                          "load_seconds": round(time.perf_counter() - t0, 2)}

    def load(self) -> Dict[str, Any]:
        """Eagerly load (used by the smoke test). Returns ``load_info``."""
        self._load()
        return self.load_info

    @staticmethod
    def _free() -> None:
        try:
            import gc
            import torch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass

    def unload(self) -> None:
        """Drop all references and release GPU memory so another model can be loaded."""
        model = self._model
        self._model = None
        self._processor = None
        del model
        self._free()

    # -- inference ----------------------------------------------------------- #
    def _build_inputs(self, images: Sequence[Image.Image], prompt: str, system: Optional[str]) -> Any:
        proc = self._processor
        pil = [im.convert("RGB") for im in images]
        content: List[Dict[str, Any]] = [{"type": "image"} for _ in pil] + [{"type": "text", "text": prompt}]
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
        messages.append({"role": "user", "content": content})
        try:                                    # route of the official model card (text template, then processor with PIL images)
            text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            self.load_info["input_route"] = "template-text + processor(images=)"
            return proc(text=[text], images=pil or None, padding=True, return_tensors="pt")
        except (TypeError, ValueError, KeyError) as first:
            content = [{"type": "image", "image": im} for im in pil] + [{"type": "text", "text": prompt}]
            messages[-1] = {"role": "user", "content": content}
            try:
                out = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
                self.load_info["input_route"] = "apply_chat_template(tokenize=True)"
                return out
            except Exception as second:  # noqa: BLE001
                raise VLMError(f"could not build model inputs: {short(str(first), 160)} / {short(str(second), 160)}") from second

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        import torch
        self._load()
        inference_t0 = time.perf_counter()
        try:
            proc, model = self._processor, self._model
            inputs = self._build_inputs(images, prompt + ("\nReturn ONLY valid JSON." if json_mode else ""), system)
            try:
                inputs = inputs.to(model.device, dtype=getattr(model, "dtype", None))
            except TypeError:
                inputs = inputs.to(model.device)
            in_len = int(inputs["input_ids"].shape[-1])
            gen_kwargs: Dict[str, Any] = {"max_new_tokens": int(max_tokens)}
            if temperature and temperature > 0:
                gen_kwargs.update(do_sample=True, temperature=float(temperature))
            else:
                gen_kwargs.update(do_sample=False)
            with torch.inference_mode():
                out = model.generate(**inputs, **gen_kwargs)
            new_tokens = out[:, in_len:]
            text = proc.batch_decode(new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            n_new = int(new_tokens.shape[-1])
            del inputs, out, new_tokens                   # release temporaries before the caller empties the cache
            return VLMResponse(text=text.strip(), model_id=self.model_id, provider=self.provider,
                               input_tokens=in_len, output_tokens=n_new, family=self.family)
        finally:
            self.load_info["last_inference_seconds"] = round(time.perf_counter() - inference_t0, 3)

    def describe(self) -> Dict[str, Any]:
        d = super().describe()
        d.update(quantization=self.quantization, device=self.device, load_status=self.load_status,
                 load_info=self.load_info or None)
        return d


# --------------------------------------------------------------------------- #
# HTTP transport shared by hosted adapters
# --------------------------------------------------------------------------- #
class HttpTransport:
    """POST JSON with timeouts and bounded exponential-backoff retries (429/5xx/network errors)."""

    RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}

    def __init__(self, timeout: float = 120.0, max_retries: int = 3, backoff: float = 1.5,
                 sleep: Callable[[float], None] = time.sleep, session: Any = None) -> None:
        self.timeout, self.max_retries, self.backoff, self.sleep = timeout, max_retries, backoff, sleep
        self._session = session

    def _sess(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def post_json(self, url: str, headers: Dict[str, str], payload: Dict[str, Any]) -> Dict[str, Any]:
        import requests
        last: Optional[str] = None
        for attempt in range(self.max_retries + 1):
            try:
                r = self._sess().post(url, headers=headers, json=payload, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = f"network error: {type(exc).__name__}"
                if attempt == self.max_retries:
                    raise VLMUnavailable(f"Could not reach {urlparse(url).netloc}: {last}. "
                                         "Check the connection, proxy and firewall settings.") from exc
                self.sleep(self.backoff ** attempt + random.random() * 0.25)
                continue
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError as exc:
                    raise VLMError("provider returned a non-JSON 200 response") from exc
            body = ""
            try:
                err = r.json()
                body = short(json.dumps(err.get("error", err)) if isinstance(err, dict) else str(err), 300)
            except ValueError:
                body = short(r.text, 200)
            if r.status_code in (401, 403):
                raise VLMAuthError(f"{urlparse(url).netloc} rejected the credentials (HTTP {r.status_code}): {body}")
            if r.status_code in self.RETRY_STATUS and attempt < self.max_retries:
                try:
                    wait = float(r.headers.get("retry-after", "")) if r.headers.get("retry-after") else 0.0
                except ValueError:
                    wait = 0.0
                self.sleep(max(wait, self.backoff ** attempt) + random.random() * 0.25)
                last = f"HTTP {r.status_code}"
                continue
            if r.status_code == 429:
                raise VLMRateLimit(f"rate limited after {self.max_retries} retries: {body}")
            raise VLMError(f"HTTP {r.status_code} from {urlparse(url).netloc}: {body}")
        raise VLMError(f"request failed ({last})")  # pragma: no cover


class RemoteVLM(VisionLanguageModel):
    """Common behaviour for hosted adapters: key lookup, consent gate, upload encoding."""
    remote = True
    api_key_env: str = ""
    api_key_env_alt: Tuple[str, ...] = ()
    require_key = True

    def __init__(self, model_id: str, *, pricing: Optional[Pricing] = None, timeout: float = 120.0,
                 max_retries: int = 3, policy: Optional[ConsentPolicy] = None, family: Optional[str] = None,
                 transport: Optional[HttpTransport] = None, upload_fmt: str = "auto") -> None:
        self.model_id = model_id
        self.pricing = pricing or Pricing()
        self.family = family or infer_family(model_id, self.provider)
        self._policy = policy
        self.upload_fmt = upload_fmt
        self.transport = transport or HttpTransport(timeout=timeout, max_retries=max_retries)

    @property
    def policy(self) -> ConsentPolicy:
        return self._policy or get_policy()

    def _key(self) -> Optional[str]:
        for name in (self.api_key_env, *self.api_key_env_alt):
            if name and os.environ.get(name):
                return os.environ[name]
        return None

    def available(self) -> Tuple[bool, str]:
        if self.require_key and not self._key():
            names = " or ".join(n for n in (self.api_key_env, *self.api_key_env_alt) if n)
            return False, f"API key not set: export {names} (keys are read from the environment only)"
        return True, ""

    def _encode(self, images: Sequence[Image.Image], purpose: str = "") -> List[Tuple[str, str]]:
        """Encode (metadata-stripped, downscaled) and pass the consent gate BEFORE any network use."""
        enc = [encode_for_upload(im, self.policy.max_image_side, fmt=self.upload_fmt) for im in images]
        if self.remote and enc:
            self.policy.require(self.provider, self.model_id, len(enc), sum(len(b) for b, _ in enc),
                                getattr(self, "_purpose", "") or purpose)
        return [(base64.b64encode(b).decode("ascii"), mime) for b, mime in enc]

    def _finish(self, text: str, in_tok: Optional[int], out_tok: Optional[int]) -> VLMResponse:
        return VLMResponse(text=text.strip(), model_id=self.model_id, provider=self.provider,
                           input_tokens=in_tok, output_tokens=out_tok,
                           cost_usd=self.pricing.cost(in_tok, out_tok), remote=self.remote, family=self.family)


class OpenAICompatibleVLM(RemoteVLM):
    """``POST {base_url}/chat/completions`` with ``image_url`` data-URI parts.

    Works with OpenAI and any OpenAI-compatible server. A ``base_url`` on localhost / a private
    network is treated as **local** (no consent needed, nothing leaves the machine).
    """
    provider = "openai"
    api_key_env = "OPENAI_API_KEY"

    def __init__(self, model_id: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: Optional[str] = None, provider: Optional[str] = None,
                 max_tokens_param: Optional[str] = None, extra_body: Optional[Dict[str, Any]] = None,
                 **kw: Any) -> None:
        self.base_url = base_url.rstrip("/")
        local = is_local_url(self.base_url)
        if provider:
            self.provider = provider
        elif local:
            self.provider = "openai-compatible-local"
        if api_key_env:
            self.api_key_env = api_key_env
        elif "api.openai.com" not in self.base_url:
            # Never forward the user's OPENAI_API_KEY to some other host (local server, proxy, ...):
            # other endpoints need their own, explicitly named variable.
            self.api_key_env = "EAIC_OPENAI_COMPAT_API_KEY"
        super().__init__(model_id, **kw)
        self.remote = not local
        self.require_key = not local
        self.max_tokens_param = max_tokens_param or ("max_completion_tokens" if "api.openai.com" in self.base_url
                                                    else "max_tokens")
        self.extra_body = extra_body or {}

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        parts: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
        for b64, mime in self._encode(images, "chat/completions"):
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        messages: List[Dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": parts})
        payload: Dict[str, Any] = {"model": self.model_id, "messages": messages,
                                   self.max_tokens_param: int(max_tokens), **self.extra_body}
        if temperature is not None:
            payload["temperature"] = float(temperature)
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        key = self._key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        data = self.transport.post_json(f"{self.base_url}/chat/completions", headers, payload)
        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise VLMError(f"unexpected response shape from {self.provider}: {short(json.dumps(data), 200)}") from exc
        if isinstance(text, list):                       # some servers return content parts
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict))
        u = data.get("usage") or {}
        return self._finish(text, u.get("prompt_tokens"), u.get("completion_tokens"))


class AnthropicVLM(RemoteVLM):
    """Anthropic Messages API (``/v1/messages``) with base64 image blocks."""
    provider = "anthropic"
    api_key_env = "ANTHROPIC_API_KEY"
    VERSION = "2023-06-01"

    def __init__(self, model_id: str, base_url: str = "https://api.anthropic.com", **kw: Any) -> None:
        super().__init__(model_id, **kw)
        self.base_url = base_url.rstrip("/")

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        content: List[Dict[str, Any]] = []
        for b64, mime in self._encode(images, "messages"):
            content.append({"type": "image", "source": {"type": "base64", "media_type": mime, "data": b64}})
        content.append({"type": "text", "text": prompt + ("\nReturn ONLY valid JSON, no prose." if json_mode else "")})
        payload: Dict[str, Any] = {"model": self.model_id, "max_tokens": int(max_tokens),
                                   "messages": [{"role": "user", "content": content}]}
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = float(temperature)
        headers = {"x-api-key": self._key() or "", "anthropic-version": self.VERSION,
                   "content-type": "application/json"}
        data = self.transport.post_json(f"{self.base_url}/v1/messages", headers, payload)
        try:
            text = "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as exc:
            raise VLMError(f"unexpected response shape from anthropic: {short(json.dumps(data), 200)}") from exc
        u = data.get("usage") or {}
        return self._finish(text, u.get("input_tokens"), u.get("output_tokens"))


class GeminiVLM(RemoteVLM):
    """Google Gemini ``generateContent`` (``generativelanguage.googleapis.com``) with inline image data."""
    provider = "gemini"
    api_key_env = "GEMINI_API_KEY"
    api_key_env_alt = ("GOOGLE_API_KEY",)

    def __init__(self, model_id: str, base_url: str = "https://generativelanguage.googleapis.com/v1beta", **kw: Any) -> None:
        super().__init__(model_id, **kw)
        self.base_url = base_url.rstrip("/")

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        parts: List[Dict[str, Any]] = [{"inline_data": {"mime_type": mime, "data": b64}}
                                       for b64, mime in self._encode(images, "generateContent")]
        parts.append({"text": prompt})
        gen_cfg: Dict[str, Any] = {"maxOutputTokens": int(max_tokens)}
        if temperature is not None:
            gen_cfg["temperature"] = float(temperature)
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: Dict[str, Any] = {"contents": [{"role": "user", "parts": parts}], "generationConfig": gen_cfg}
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        headers = {"x-goog-api-key": self._key() or "", "content-type": "application/json"}
        data = self.transport.post_json(f"{self.base_url}/models/{self.model_id}:generateContent", headers, payload)
        try:
            cand = data["candidates"][0]
            text = "".join(p.get("text", "") for p in cand.get("content", {}).get("parts", []))
        except (KeyError, IndexError, TypeError) as exc:
            block = (data.get("promptFeedback") or {}).get("blockReason")
            raise VLMError("Gemini returned no candidate" + (f" (blocked: {block})" if block else "")) from exc
        u = data.get("usageMetadata") or {}
        out_tok = (u.get("candidatesTokenCount") or 0) + (u.get("thoughtsTokenCount") or 0) or None
        return self._finish(text, u.get("promptTokenCount"), out_tok)
