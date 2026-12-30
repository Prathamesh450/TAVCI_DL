"""GPU/CPU memory monitoring and a model-residency manager.

Target: a laptop with 8 GB VRAM and 16 GB RAM, where a 3-9B vision-language model, a detector, CLIP and an
independent verifier cannot all be resident at once.

Policy (``MemoryPolicy``)
-------------------------
* At most ``max_resident_large`` models above ``small_model_gb`` are resident; loading another **evicts the least recently
  used** one first (sequential loading). Small models (CLIP) may stay resident.
* Before a load, the manager compares the model's *estimated* footprint with the free VRAM budget. If it cannot fit even after
  evicting everything it raises :class:`InsufficientMemory` **before** touching the weights, with advice. Estimates are rough
  (weights x bytes-per-parameter + fixed overhead); real numbers are measured by :class:`MemoryMonitor` and reported.
* Quantization that was *required* is never silently dropped (see ``HFLocalVLM``: :class:`QuantizationUnavailable`).
* CUDA out-of-memory during a call is caught, memory is cleaned, and :class:`CudaOOM` is raised. A CPU retry happens only if
  ``cpu_fallback == "allow"`` and the model is small enough for system RAM; it is logged as an event, never silent.
* Everything is recorded in ``events`` and ``MemoryMonitor.history`` for the JSON reports.

The torch/CUDA calls are behind a ``MemoryBackend`` so the logic is unit-testable without a GPU.
"""
from __future__ import annotations

import gc
import os
import re
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from .vision_types import VLMError

GB = 1024 ** 3


class MemoryPolicyError(VLMError):
    """Base class: the memory policy prevented or interrupted an operation."""


class InsufficientMemory(MemoryPolicyError):
    pass


class QuantizationUnavailable(MemoryPolicyError):
    pass


class CudaOOM(MemoryPolicyError):
    pass


# --------------------------------------------------------------------------- #
# Backend (real torch or a fake for tests)
# --------------------------------------------------------------------------- #
class MemoryBackend:
    """Abstract GPU memory source. All sizes in bytes. ``None`` = not applicable (no CUDA)."""
    name = "none"

    def has_cuda(self) -> bool:
        return False

    def device_name(self) -> Optional[str]:
        return None

    def total(self) -> Optional[int]:
        return None

    def free(self) -> Optional[int]:
        return None

    def allocated(self) -> Optional[int]:
        return None

    def reserved(self) -> Optional[int]:
        return None

    def peak_allocated(self) -> Optional[int]:
        return None

    def peak_reserved(self) -> Optional[int]:
        return None

    def reset_peak(self) -> None:
        pass

    def empty_cache(self) -> None:
        pass

    def is_oom(self, exc: BaseException) -> bool:
        return "out of memory" in str(exc).lower()


class TorchBackend(MemoryBackend):
    name = "torch"

    def __init__(self, device: int = 0) -> None:
        import torch
        self.torch, self.dev = torch, device

    def has_cuda(self) -> bool:
        return bool(self.torch.cuda.is_available())

    def device_name(self) -> Optional[str]:
        return self.torch.cuda.get_device_name(self.dev) if self.has_cuda() else None

    def total(self) -> Optional[int]:
        return int(self.torch.cuda.get_device_properties(self.dev).total_memory) if self.has_cuda() else None

    def free(self) -> Optional[int]:
        return int(self.torch.cuda.mem_get_info(self.dev)[0]) if self.has_cuda() else None

    def allocated(self) -> Optional[int]:
        return int(self.torch.cuda.memory_allocated(self.dev)) if self.has_cuda() else None

    def reserved(self) -> Optional[int]:
        return int(self.torch.cuda.memory_reserved(self.dev)) if self.has_cuda() else None

    def peak_allocated(self) -> Optional[int]:
        return int(self.torch.cuda.max_memory_allocated(self.dev)) if self.has_cuda() else None

    def peak_reserved(self) -> Optional[int]:
        return int(self.torch.cuda.max_memory_reserved(self.dev)) if self.has_cuda() else None

    def reset_peak(self) -> None:
        if self.has_cuda():
            self.torch.cuda.reset_peak_memory_stats(self.dev)

    def empty_cache(self) -> None:
        if self.has_cuda():
            self.torch.cuda.empty_cache()
            try:
                self.torch.cuda.ipc_collect()
            except Exception:  # noqa: BLE001
                pass

    def is_oom(self, exc: BaseException) -> bool:
        oom = getattr(self.torch.cuda, "OutOfMemoryError", None)
        return (oom is not None and isinstance(exc, oom)) or "out of memory" in str(exc).lower()


def default_backend() -> MemoryBackend:
    try:
        return TorchBackend()
    except Exception:  # noqa: BLE001 - torch missing
        return MemoryBackend()


def process_ram_bytes() -> Tuple[Optional[int], Optional[int]]:
    """(resident set size of this process, available system RAM)."""
    try:
        import psutil
        return int(psutil.Process().memory_info().rss), int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return None, None


def system_ram_bytes() -> Tuple[Optional[int], Optional[int]]:
    """(total installed system RAM, currently available system RAM)."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:  # noqa: BLE001
        return None, None


# Config-derived maximum tensor dimensions for supported checkpoints. Token
# embeddings can be larger than the dense MLP matrices, especially in Qwen.
# Transformers 5.22 streams safetensors via Windows pread, meta-initializes the
# module graph, and synchronizes on-the-fly quantization. Host staging is thus
# bounded by a tensor plus conversion workspace, not the entire model. These
# are estimates from config.json and must be replaced by measured peaks.
_STREAMING_WEIGHT_PROFILES = {
    # text hidden, text intermediate, vocab, vision hidden, vision intermediate
    "qwen/qwen2.5-vl-3b-instruct": (2048, 11008, 151936, 1280, 3420),
    "qwen/qwen2.5-vl-7b-instruct": (3584, 18944, 152064, 1280, 3420),
    "llava-hf/llava-1.5-7b-hf": (4096, 11008, 32000, 1024, 4096),
    "huggingfacetb/smolvlm-instruct": (2048, 8192, 49152, 1152, 4304),
}


def estimate_streaming_load_peak_ram_gb(model_id: str, dtype_bytes: int = 2) -> Optional[float]:
    """Estimated transient RAM for synchronous safetensors loading.

    Unknown architectures return None and use conservative whole-model staging.
    The 1.5x multiplier accounts for the largest materialized tensor plus a
    conversion workspace; 0.08 GiB is the minimum loader/buffer allowance.
    """
    profile = _STREAMING_WEIGHT_PROFILES.get(model_id.lower().rstrip("/"))
    if profile is None:
        return None
    text_hidden, text_intermediate, vocab_size, vision_hidden, vision_intermediate = profile
    largest_params = max(text_hidden * text_intermediate, vocab_size * text_hidden,
                         vision_hidden * vision_intermediate)
    return round(max(0.08, largest_params * int(dtype_bytes) / GB * 1.5), 3)


def gb(x: Optional[float]) -> Optional[float]:
    return None if x is None else round(x / GB, 3)


# --------------------------------------------------------------------------- #
# Monitoring
# --------------------------------------------------------------------------- #
@dataclass
class MemorySnapshot:
    label: str
    t: float
    vram_allocated_gb: Optional[float]
    vram_reserved_gb: Optional[float]
    vram_free_gb: Optional[float]
    vram_total_gb: Optional[float]
    ram_process_gb: Optional[float]
    ram_total_gb: Optional[float]
    ram_available_gb: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class MemoryMonitor:
    def __init__(self, backend: Optional[MemoryBackend] = None) -> None:
        self.backend = backend or default_backend()
        self.history: List[MemorySnapshot] = []
        self.peak_ram_gb: Optional[float] = None
        self.peak_ram_call_gb: Optional[float] = None
        self.minimum_available_ram_call_gb: Optional[float] = None
        self.peak_ram_operation_gb: Optional[float] = None
        self.minimum_available_ram_operation_gb: Optional[float] = None
        self.peak_vram_allocated_operation_gb: Optional[float] = None
        self.peak_vram_reserved_operation_gb: Optional[float] = None

    def snapshot(self, label: str = "") -> MemorySnapshot:
        b = self.backend
        rss, avail = process_ram_bytes()
        total, _ = system_ram_bytes()
        s = MemorySnapshot(label, time.time(), gb(b.allocated()), gb(b.reserved()), gb(b.free()), gb(b.total()),
                           gb(rss), gb(total), gb(avail))
        if s.ram_process_gb is not None:
            self.peak_ram_gb = max(self.peak_ram_gb or 0.0, s.ram_process_gb)
        self.history.append(s)
        return s

    def reset_peak(self) -> None:
        self.backend.reset_peak()

    def peaks(self) -> Dict[str, Optional[float]]:
        b = self.backend
        return {"peak_vram_allocated_gb": gb(b.peak_allocated()), "peak_vram_reserved_gb": gb(b.peak_reserved()),
                "peak_ram_process_gb": self.peak_ram_gb,
                "peak_ram_process_gb_this_call": self.peak_ram_call_gb,
                "minimum_available_system_ram_gb_this_call": self.minimum_available_ram_call_gb,
                "peak_ram_process_gb_operation": self.peak_ram_operation_gb,
                "minimum_available_system_ram_gb_operation": self.minimum_available_ram_operation_gb,
                "peak_vram_allocated_gb_operation": self.peak_vram_allocated_operation_gb,
                "peak_vram_reserved_gb_operation": self.peak_vram_reserved_operation_gb}

    def reset_operation(self) -> None:
        """Start aggregation for one end-to-end operation across sequential model calls."""
        self.peak_ram_operation_gb = None
        self.minimum_available_ram_operation_gb = None
        self.peak_vram_allocated_operation_gb = None
        self.peak_vram_reserved_operation_gb = None

    def _accumulate_operation(self, peak_rss: Optional[float], min_available: Optional[float]) -> None:
        if peak_rss is not None:
            self.peak_ram_operation_gb = max(self.peak_ram_operation_gb or 0.0, peak_rss)
        if min_available is not None:
            self.minimum_available_ram_operation_gb = min(
                self.minimum_available_ram_operation_gb if self.minimum_available_ram_operation_gb is not None else min_available,
                min_available)

    def _accumulate_vram_operation(self) -> None:
        allocated, reserved = gb(self.backend.peak_allocated()), gb(self.backend.peak_reserved())
        if allocated is not None:
            self.peak_vram_allocated_operation_gb = max(self.peak_vram_allocated_operation_gb or 0.0, allocated)
        if reserved is not None:
            self.peak_vram_reserved_operation_gb = max(self.peak_vram_reserved_operation_gb or 0.0, reserved)

    @contextmanager
    def track(self, label: str) -> Iterator[Dict[str, Any]]:
        """Sample process/system RAM and capture CUDA peaks while the call is active."""
        self.reset_peak()
        out: Dict[str, Any] = {"label": label}
        out["before"] = self.snapshot(label + ":before").to_dict()
        sample = {"peak_rss": out["before"].get("ram_process_gb"),
                  "min_available": out["before"].get("ram_available_gb")}
        stop = threading.Event()

        def sample_ram() -> None:
            while not stop.wait(0.05):
                rss, available = process_ram_bytes()
                rss_gb, available_gb = gb(rss), gb(available)
                if rss_gb is not None:
                    sample["peak_rss"] = max(sample["peak_rss"] or 0.0, rss_gb)
                if available_gb is not None:
                    sample["min_available"] = min(sample["min_available"] if sample["min_available"] is not None else available_gb,
                                                   available_gb)

        sampler = threading.Thread(target=sample_ram, name=f"ram-monitor:{label}", daemon=True)
        sampler.start()
        t0 = time.perf_counter()
        try:
            yield out
        finally:
            stop.set()
            sampler.join(timeout=0.5)
            out["seconds"] = round(time.perf_counter() - t0, 3)
            out["after"] = self.snapshot(label + ":after").to_dict()
            after_rss = out["after"].get("ram_process_gb")
            after_available = out["after"].get("ram_available_gb")
            if after_rss is not None:
                sample["peak_rss"] = max(sample["peak_rss"] or 0.0, after_rss)
            if after_available is not None:
                sample["min_available"] = min(sample["min_available"] if sample["min_available"] is not None else after_available,
                                               after_available)
            self.peak_ram_call_gb = sample["peak_rss"]
            self.minimum_available_ram_call_gb = sample["min_available"]
            self._accumulate_operation(self.peak_ram_call_gb, self.minimum_available_ram_call_gb)
            self._accumulate_vram_operation()
            out["peak_ram_process_gb_this_call"] = self.peak_ram_call_gb
            out["minimum_available_system_ram_gb_this_call"] = self.minimum_available_ram_call_gb
            out.update(self.peaks())

    def report(self) -> Dict[str, Any]:
        return {"backend": self.backend.name, "cuda": self.backend.has_cuda(), "device": self.backend.device_name(),
                "total_vram_gb": gb(self.backend.total()), **self.peaks(),
                "operation_memory_sampling_scope": "aggregate of tracked load/inference-call peaks; RAM sampling gaps between calls may miss short transients",
                "snapshots": [s.to_dict() for s in self.history[-40:]]}


# --------------------------------------------------------------------------- #
# Footprint estimation
# --------------------------------------------------------------------------- #
BYTES_PER_PARAM = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "auto": 2.0, "8bit": 1.1, "4bit": 0.58}


def params_from_id(model_id: str) -> Optional[float]:
    """Parameter count in billions guessed from an id like 'Qwen2.5-VL-3B-Instruct' (None if not present)."""
    m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])", model_id.replace("_", "-"))
    return float(m.group(1)) if m else None


def estimate_vram_gb(params_b: Optional[float], dtype: str = "bf16", quantization: Optional[str] = None,
                     overhead_gb: float = 1.0, vision_extra_frac: float = 0.15) -> Optional[float]:
    """Rough resident footprint: params x bytes/param (+15 % for the vision tower, which the nominal LLM size omits) + overhead
    for activations/KV cache/CUDA context. An ESTIMATE; measured values come from ``MemoryMonitor``."""
    if params_b is None:
        return None
    bpp = BYTES_PER_PARAM.get(quantization or dtype, 2.0)
    return params_b * (1.0 + vision_extra_frac) * bpp + overhead_gb


# --------------------------------------------------------------------------- #
# Policy and manager
# --------------------------------------------------------------------------- #
@dataclass
class MemoryPolicy:
    vram_budget_gb: Optional[float] = None      # None: total VRAM minus reserve
    vram_reserve_gb: float = 1.0                # headroom for the display/OS/CUDA context/fragmentation
    max_resident_large: int = 1                 # large models resident at once
    small_model_gb: float = 1.0                 # below this a model does not count as large
    cpu_fallback: str = "never"                 # never | allow
    ram_reserve_gb: float = 3.0
    release_temporaries: bool = True            # empty the CUDA cache after each call

    def validate(self) -> "MemoryPolicy":
        if self.cpu_fallback not in ("never", "allow"):
            raise ValueError("cpu_fallback must be 'never' or 'allow'")
        if self.max_resident_large < 1:
            raise ValueError("max_resident_large must be >= 1")
        if self.ram_reserve_gb < 1.0:
            raise ValueError("ram_reserve_gb must be >= 1 GB; the default 3 GB reserve is recommended on Windows")
        return self

    @classmethod
    def from_env(cls, env: Optional[Dict[str, str]] = None) -> "MemoryPolicy":
        e = os.environ if env is None else env
        p = cls()
        if e.get("EAIC_VRAM_BUDGET_GB"):
            p.vram_budget_gb = float(e["EAIC_VRAM_BUDGET_GB"])
        if e.get("EAIC_VRAM_RESERVE_GB"):
            p.vram_reserve_gb = float(e["EAIC_VRAM_RESERVE_GB"])
        if e.get("EAIC_RAM_RESERVE_GB"):
            p.ram_reserve_gb = float(e["EAIC_RAM_RESERVE_GB"])
        if e.get("EAIC_MAX_RESIDENT"):
            p.max_resident_large = int(e["EAIC_MAX_RESIDENT"])
        if e.get("EAIC_CPU_FALLBACK"):
            p.cpu_fallback = e["EAIC_CPU_FALLBACK"].lower()
        return p.validate()


@dataclass
class _Resident:
    name: str
    obj: Any
    est_gb: Optional[float]
    large: bool
    device: str
    loaded_at: float


class ResidencyManager:
    """Keeps the set of resident models within the memory policy. Models must offer ``unload()``; optional attributes:
    ``estimate_vram_gb() -> float|None`` and ``device_hint`` (``'cuda'|'cpu'``)."""

    def __init__(self, policy: Optional[MemoryPolicy] = None, monitor: Optional[MemoryMonitor] = None) -> None:
        self.policy = (policy or MemoryPolicy()).validate()
        self.monitor = monitor or MemoryMonitor()
        self.resident: "OrderedDict[str, _Resident]" = OrderedDict()
        self.events: List[Dict[str, Any]] = []

    # -- bookkeeping --------------------------------------------------------- #
    def _log(self, kind: str, **kw: Any) -> None:
        self.events.append({"t": round(time.time(), 3), "event": kind, **kw})

    @property
    def budget_gb(self) -> Optional[float]:
        backend = self.monitor.backend
        total, free = gb(backend.total()), gb(backend.free())
        if total is None or free is None:
            return self.policy.vram_budget_gb
        # Free bytes already exclude resident weights. Add their tracked estimates
        # back before admission math, then retain the configured OS/display reserve.
        resident_estimate = sum(r.est_gb or 0.0 for r in self.resident.values() if r.device == "cuda")
        capacity = min(total, free + resident_estimate) - self.policy.vram_reserve_gb
        cap = self.policy.vram_budget_gb if self.policy.vram_budget_gb is not None else total
        return max(0.0, min(float(cap), capacity))

    def resident_names(self) -> List[str]:
        return list(self.resident)

    def _large(self) -> List[_Resident]:
        return [r for r in self.resident.values() if r.large and r.device == "cuda"]

    # -- eviction -------------------------------------------------------------- #
    def free_memory(self) -> None:
        """Run GC and release cached CUDA blocks."""
        gc.collect()
        self.monitor.backend.empty_cache()

    def release(self, name: str, reason: str = "") -> bool:
        r = self.resident.pop(name, None)
        if r is None:
            return False
        before = gb(self.monitor.backend.allocated())
        try:
            r.obj.unload()
        except Exception as e:  # noqa: BLE001
            self._log("unload_error", model=name, error=str(e)[:200])
        r.obj = None
        del r
        self.free_memory()
        self._log("unload", model=name, reason=reason, vram_allocated_before_gb=before, vram_allocated_after_gb=gb(self.monitor.backend.allocated()))
        return True

    def release_all(self, reason: str = "release_all") -> None:
        for n in list(self.resident):
            self.release(n, reason)

    # -- admission ------------------------------------------------------------- #
    def ensure(self, name: str, obj: Any, est_gb: Optional[float] = None) -> str:
        """Make ``obj`` resident under the policy (evicting LRU models). Returns the device it will use ('cuda'|'cpu')."""
        if name in self.resident:
            if self.resident[name].obj is obj:
                self.resident.move_to_end(name)
                return self.resident[name].device
            self.release(name, "replaced by another instance with the same name")
        est = est_gb if est_gb is not None else (obj.estimate_vram_gb() if hasattr(obj, "estimate_vram_gb") else None)
        b, pol = self.monitor.backend, self.policy
        device = getattr(obj, "device_hint", None) or ("cuda" if b.has_cuda() else "cpu")
        if device == "cuda" and not b.has_cuda():
            device = "cpu"
        large = (est is None) or est >= pol.small_model_gb
        if device == "cuda":
            # 1. sequential residency: evict LRU large models beyond the cap
            while large and len(self._large()) >= pol.max_resident_large:
                self.release(next(r.name for r in self.resident.values() if r.large and r.device == "cuda"), "sequential residency")
            # 2. fit check against the budget
            budget = self.budget_gb
            if est is not None and budget is not None:
                used = sum(r.est_gb or 0.0 for r in self.resident.values() if r.device == "cuda")
                while used + est > budget and any(r.device == "cuda" for r in self.resident.values()):
                    victim = next(r.name for r in self.resident.values() if r.device == "cuda")
                    self.release(victim, "make room")
                    used = sum(r.est_gb or 0.0 for r in self.resident.values() if r.device == "cuda")
                if used + est > budget:
                    device = self._no_fit(name, est, budget)
            elif est is None:
                self._log("estimate_unknown", model=name, note="footprint unknown: cannot pre-check VRAM; load may fail with CudaOOM")
        self.resident[name] = _Resident(name, obj, est, large, device, time.time())
        self._log("admit", model=name, est_gb=None if est is None else round(est, 2), device=device,
                  resident=self.resident_names(), vram_free_gb=gb(b.free()))
        return device

    def _no_fit(self, name: str, est: float, budget: float) -> str:
        msg = (f"'{name}' needs about {est:.1f} GB of VRAM (estimate) but the budget is {budget:.1f} GB "
               f"(total minus {self.policy.vram_reserve_gb:g} GB reserve). Options: enable 4-bit/8-bit quantization, choose a smaller model, "
               "lower image resolution (max_pixels), close other GPU applications")
        if self.policy.cpu_fallback == "allow":
            rss, avail = process_ram_bytes()
            need_ram = est
            if avail is not None and gb(avail) - self.policy.ram_reserve_gb >= need_ram:
                self._log("cpu_fallback", model=name, reason="does not fit in VRAM budget", est_gb=round(est, 2))
                return "cpu"
            ram_reason = "could not be measured" if avail is None else f"only {gb(avail)} GB is currently available"
            raise InsufficientMemory(msg + f"; CPU fallback was requested, but RAM {ram_reason} (reserve "
                                     f"{self.policy.ram_reserve_gb:.1f} GB, estimated model memory {need_ram:.1f} GB).")
        raise InsufficientMemory(msg + ". CPU fallback is disabled (EAIC_CPU_FALLBACK=never).")

    # -- guarded execution ---------------------------------------------------- #
    def run(self, name: str, obj: Any, fn: Callable[[], Any], est_gb: Optional[float] = None) -> Any:
        """Ensure ``obj`` is resident, run ``fn``, and turn CUDA OOM into :class:`CudaOOM` after cleanup."""
        device = self.ensure(name, obj, est_gb)
        if hasattr(obj, "device_hint") and getattr(obj, "device_hint") != device and device == "cpu":
            obj.device_hint = "cpu"                      # honour a policy-approved CPU placement
        b = self.monitor.backend
        with self.monitor.track(f"model:{name}") as metrics:
            try:
                out = fn()
            except BaseException as e:  # noqa: BLE001
                if isinstance(e, MemoryPolicyError) or not b.is_oom(e):
                    raise
                self._log("oom", model=name, error=str(e)[:200])
                self.release(name, "after CUDA OOM")
                self.free_memory()
                raise CudaOOM(f"CUDA out of memory while running '{name}'. The model was unloaded and memory released. "
                              "Reduce image resolution (max_pixels), enable quantization, close other GPU programs, or use a smaller model.") from e
        self._log("execution_memory", model=name, seconds=metrics.get("seconds"),
                  peak_vram_allocated_gb=metrics.get("peak_vram_allocated_gb"),
                  peak_vram_reserved_gb=metrics.get("peak_vram_reserved_gb"),
                  peak_ram_process_gb=metrics.get("peak_ram_process_gb"))
        if self.policy.release_temporaries:
            self.monitor.backend.empty_cache()
        return out

    def report(self) -> Dict[str, Any]:
        return {"policy": self.policy.__dict__, "budget_gb": self.budget_gb, "resident": self.resident_names(), "events": self.events[-60:],
                "monitor": self.monitor.report()}
