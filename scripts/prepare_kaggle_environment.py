"""Check Kaggle dependencies and optionally install missing TAVCI packages without replacing PyTorch."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ROOT / "requirements" / "cloud-kaggle.txt"

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--install", action="store_true", help="install requirements; torch/torchvision are intentionally excluded")
    ap.add_argument("--quantized", action="store_true", help="also ensure bitsandbytes is installed for an NF4/8-bit request")
    a = ap.parse_args(argv)
    import torch
    before = {"version": torch.__version__, "cuda": torch.version.cuda, "available": torch.cuda.is_available()}
    if not before["available"]:
        print(json.dumps({"torch": before, "error": "No CUDA device. Select Kaggle's free GPU accelerator and rerun."}, indent=2))
        return 2
    if a.install:
        subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", "-r", str(PACKAGES)], check=True)
        if a.quantized:
            try:
                importlib.metadata.version("bitsandbytes")
            except importlib.metadata.PackageNotFoundError:
                subprocess.run([sys.executable, "-m", "pip", "install", "--upgrade-strategy", "only-if-needed", "bitsandbytes>=0.50.2,<1"], check=True)
    import torch as torch_after
    after = {"version": torch_after.__version__, "cuda": torch_after.version.cuda, "available": torch_after.cuda.is_available()}
    if after != before:
        print(json.dumps({"error": "Dependency setup changed the preinstalled PyTorch/CUDA runtime; refusing inference", "before": before, "after": after}, indent=2))
        return 3
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    if a.quantized and tuple(torch.cuda.get_device_capability(0)) < (6, 0):
        print("This GPU compute capability is below the project's configured bitsandbytes minimum; refusing quantized inference.")
        return 4
    print(json.dumps({"torch": before, "gpu": props.name, "compute_capability": torch.cuda.get_device_capability(0),
                      "free_vram_bytes": int(free), "total_vram_bytes": int(total),
                      "bitsandbytes": importlib.metadata.version("bitsandbytes") if a.quantized else None,
                      "torch_unchanged": True}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
