"""Collect facts about the machine and the Python environment that decide whether a local VLM can run.

Everything here is *observed* (imports, torch queries, ``nvidia-smi`` if present, psutil); nothing is assumed. Used by
``scripts/inspect_hardware.py`` and ``scripts/smoke_test_local.py``. Every probe is wrapped so that a missing package or driver
yields a recorded note, never a crash.
"""
from __future__ import annotations

import importlib
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional

PACKAGES = ["torch", "torchvision", "transformers", "tokenizers", "safetensors", "huggingface_hub", "accelerate", "bitsandbytes",
            "psutil", "PIL", "numpy", "cv2", "streamlit", "qwen_vl_utils", "peft", "trl", "datasets", "pytest"]
ENV_VARS = ["HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "HF_TOKEN_PATH", "TRANSFORMERS_CACHE", "PYTORCH_CUDA_ALLOC_CONF",
            "CUDA_VISIBLE_DEVICES", "EAIC_MODEL_CACHE", "EAIC_VRAM_BUDGET_GB", "EAIC_QUANT_STRICT", "EAIC_CPU_FALLBACK",
            "EAIC_VERIFIER_MODEL"]
GB = 1024 ** 3


def _version(mod: str) -> Optional[str]:
    try:
        m = importlib.import_module(mod)
        return str(getattr(m, "__version__", "installed (no __version__)"))
    except Exception as exc:  # noqa: BLE001
        return None if isinstance(exc, ImportError) else f"import failed: {type(exc).__name__}: {str(exc)[:120]}"


def nvidia_smi() -> Dict[str, Any]:
    """Driver-level view (what the GPU and driver are). NOTE: the 'CUDA Version' it prints is the highest CUDA the DRIVER supports;
    it does NOT choose the PyTorch wheel. The wheel bundles its own CUDA runtime (see torch.version.cuda)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "note": "nvidia-smi not found on PATH (no NVIDIA driver, or not on PATH)"}
    out: Dict[str, Any] = {"available": True, "path": exe}
    try:
        q = subprocess.run([exe, "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,compute_cap", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=20)
        rows = [r.strip() for r in q.stdout.strip().splitlines() if r.strip()]
        gpus = []
        for r in rows:
            parts = [x.strip() for x in r.split(",")]
            if len(parts) >= 5:
                gpus.append({"name": parts[0], "driver": parts[1], "memory_total_mib": _num(parts[2]), "memory_used_mib": _num(parts[3]),
                             "memory_free_mib": _num(parts[4]), "compute_capability": parts[5] if len(parts) > 5 else None})
        out["gpus"] = gpus
        if q.returncode != 0:
            out["error"] = (q.stderr or q.stdout)[:300]
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _num(x: str) -> Optional[float]:
    try:
        return float(x)
    except ValueError:
        return None


def torch_info() -> Dict[str, Any]:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"installed": False, "error": f"{type(exc).__name__}: {str(exc)[:160]}"}
    info: Dict[str, Any] = {"installed": True, "version": torch.__version__, "built_with_cuda": torch.version.cuda,
                            "cuda_available": bool(torch.cuda.is_available())}
    try:
        info["cudnn"] = torch.backends.cudnn.version()
    except Exception:  # noqa: BLE001
        info["cudnn"] = None
    if info["cuda_available"]:
        devs = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            devs.append({"index": i, "name": p.name, "total_memory_gb": round(p.total_memory / GB, 2),
                         "compute_capability": f"{p.major}.{p.minor}", "multi_processor_count": p.multi_processor_count})
        info["devices"] = devs
        try:
            info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
        except Exception:  # noqa: BLE001
            info["bf16_supported"] = None
        try:
            free, total = torch.cuda.mem_get_info(0)
            info["free_vram_gb_now"], info["total_vram_gb"] = round(free / GB, 2), round(total / GB, 2)
        except Exception:  # noqa: BLE001
            pass
    return info


def ram_info() -> Dict[str, Any]:
    try:
        import psutil
        vm = psutil.virtual_memory()
        return {"total_gb": round(vm.total / GB, 2), "available_gb": round(vm.available / GB, 2)}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"psutil unavailable ({type(exc).__name__}); pip install psutil"}


def disk_info(path: str) -> Dict[str, Any]:
    try:
        p = path
        while p and not os.path.exists(p):
            p = os.path.dirname(p)
        u = shutil.disk_usage(p or ".")
        return {"path": path, "free_gb": round(u.free / GB, 1)}
    except Exception as exc:  # noqa: BLE001
        return {"path": path, "error": str(exc)[:120]}


def cache_dir() -> str:
    for k in ("HF_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if os.environ.get(k):
            return os.environ[k]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def diagnose(info: Dict[str, Any]) -> List[str]:
    """Plain-language problems, most important first. Empty list = nothing detected (NOT a guarantee that a model will run)."""
    out: List[str] = []
    t, pk = info["torch"], info["packages"]
    if not t.get("installed"):
        out.append("PyTorch is not installed/importable. Install the CUDA build from https://pytorch.org/get-started/locally/")
    elif not t.get("cuda_available"):
        smi = info["nvidia_smi"]
        if smi.get("available") and smi.get("gpus"):
            out.append("An NVIDIA GPU is visible to the driver but this PyTorch cannot use it. You most likely installed the CPU-only wheel "
                       f"(torch {t.get('version')}, built_with_cuda={t.get('built_with_cuda')}). Reinstall the CUDA wheel (see docs/WINDOWS_SETUP.md).")
        else:
            out.append("No CUDA device is available to PyTorch; local VLM inference would run on the CPU (very slow, and 4-bit quantization is unavailable).")
    if t.get("cuda_available") and not pk.get("bitsandbytes"):
        out.append("bitsandbytes is not installed: 4-bit/8-bit loading will be refused (strict quantization). pip install bitsandbytes")
    if t.get("cuda_available") and not pk.get("accelerate"):
        out.append("accelerate is not installed: quantized/device_map loading needs it. pip install accelerate")
    if t.get("installed") and not pk.get("torchvision"):
        out.append("torchvision is not installed: Qwen2.5-VL's video/image processors require it in recent transformers. pip install torchvision (same CUDA build as torch)")
    if not pk.get("transformers"):
        out.append("transformers is not installed.")
    if not pk.get("psutil"):
        out.append("psutil is not installed: RAM figures will be missing. pip install psutil")
    ram = info["ram"]
    if ram.get("available_gb") is not None and ram["available_gb"] < 6:
        out.append(f"Only {ram['available_gb']} GB RAM is available right now; close other programs before loading a multi-GB model.")
    d = info["disk"]
    if d.get("free_gb") is not None and d["free_gb"] < 15:
        out.append(f"Only {d['free_gb']} GB free where the model cache lives ({d['path']}); a 3B model needs ~7 GB, a 7B ~16 GB.")
    if t.get("cuda_available") and t.get("devices"):
        gb = t["devices"][0]["total_memory_gb"]
        if gb <= 8.5:
            out.append(f"{gb} GB VRAM: full-precision (bf16) 3B+ models will not fit; use 4-bit quantization or a smaller model, and keep one large model resident at a time.")
    return out


def collect() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": {"version": sys.version.split()[0], "executable": sys.executable, "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix)},
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(), "machine": platform.machine(),
               "processor": platform.processor()},
        "cpu_count": os.cpu_count(),
        "packages": {p: _version(p) for p in PACKAGES},
        "torch": torch_info(),
        "nvidia_smi": nvidia_smi(),
        "ram": ram_info(),
        "model_cache": cache_dir(),
        "env": {k: os.environ.get(k) for k in ENV_VARS if os.environ.get(k) is not None},
    }
    info["disk"] = disk_info(info["model_cache"])
    info["diagnosis"] = diagnose(info)
    return info
