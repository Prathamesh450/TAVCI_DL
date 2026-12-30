#!/usr/bin/env python
"""Print a read-only summary of runtime, memory, disk, and optional CUDA hardware."""
from __future__ import annotations

import json
import os
import platform
import shutil
import sys
from pathlib import Path


def inspect() -> dict:
    import psutil
    vm = psutil.virtual_memory()
    root = Path(os.environ.get("TAVCI_RUNTIME_DISK", Path.cwd()))
    usage = shutil.disk_usage(root)
    report = {"python": sys.version.split()[0], "platform": platform.platform(),
              "runtime_markers": {k: os.environ.get(k) for k in
                  ("KAGGLE_KERNEL_RUN_TYPE", "LIGHTNING_STUDIO_NAME", "EAIC_EXECUTION_TARGET") if os.environ.get(k)},
              "ram_total_gib": round(vm.total / 2**30, 2), "ram_available_gib": round(vm.available / 2**30, 2),
              "disk_root": str(root), "disk_free_gib": round(usage.free / 2**30, 2),
              "torch": None, "cuda_available": False, "gpus": []}
    try:
        import torch
        report["torch"] = torch.__version__
        report["torch_cuda"] = torch.version.cuda
        report["cuda_available"] = bool(torch.cuda.is_available())
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            report["gpus"].append({"index": i, "name": p.name,
                "compute_capability": list(torch.cuda.get_device_capability(i)),
                "vram_total_gib": round(total / 2**30, 2), "vram_free_gib": round(free / 2**30, 2)})
    except ImportError:
        report["torch_error"] = "PyTorch is not installed"
    return report


if __name__ == "__main__":
    print(json.dumps(inspect(), indent=2))
