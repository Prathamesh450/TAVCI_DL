#!/usr/bin/env python
"""Inspect this machine and print/save a hardware + environment report (no model is loaded).

    python scripts/inspect_hardware.py                       # prints, and writes results/hardware/hardware_report.{json,md}
    python scripts/inspect_hardware.py --out my_report       # custom output stem

The Markdown report has a "Fill in after the smoke test" section; send me both files.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.gpu_memory import estimate_vram_gb  # noqa: E402
from src.hardware_info import collect  # noqa: E402

CANDIDATES = [  # (label, params_b, dtype, quantization)
    ("Qwen2.5-VL-3B-Instruct bf16", 3.0, "bf16", None),
    ("Qwen2.5-VL-3B-Instruct 8-bit", 3.0, "bf16", "8bit"),
    ("Qwen2.5-VL-3B-Instruct 4-bit nf4", 3.0, "bf16", "4bit"),
    ("Qwen2.5-VL-7B-Instruct 4-bit nf4", 7.0, "bf16", "4bit"),
    ("Qwen2.5-VL-7B-Instruct bf16", 7.0, "bf16", None),
]


def render_md(info: dict) -> str:
    t, smi, ram = info["torch"], info["nvidia_smi"], info["ram"]
    L = ["# Hardware / environment report", "", f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S %z')}  (observed values; nothing assumed)", ""]
    L += ["## System", f"- OS: {info['os']['system']} {info['os']['release']} ({info['os']['machine']})",
          f"- Python: {info['python']['version']} (venv: {info['python']['in_venv']}) - `{info['python']['executable']}`",
          f"- CPU threads: {info['cpu_count']}", f"- RAM: total {ram.get('total_gb')} GB, available now {ram.get('available_gb')} GB",
          f"- Model cache: `{info['model_cache']}` ({info['disk'].get('free_gb')} GB free)", ""]
    L += ["## GPU", f"- PyTorch {t.get('version')}  built with CUDA {t.get('built_with_cuda')}  -> CUDA usable by PyTorch: **{t.get('cuda_available')}**"]
    for d in t.get("devices", []):
        L.append(f"- Device {d['index']}: {d['name']}, {d['total_memory_gb']} GB, compute capability {d['compute_capability']}")
    if "bf16_supported" in t:
        L.append(f"- bf16 supported: {t['bf16_supported']}")
    if "free_vram_gb_now" in t:
        L.append(f"- VRAM free right now: {t['free_vram_gb_now']} GB of {t['total_vram_gb']} GB (the desktop/browser already use some)")
    if smi.get("available"):
        for g in smi.get("gpus", []):
            L.append(f"- nvidia-smi: {g['name']}, driver {g['driver']}, {g['memory_used_mib']:.0f}/{g['memory_total_mib']:.0f} MiB used")
        L.append("- (nvidia-smi's \"CUDA Version\" is the newest CUDA the *driver* supports; it does not select the PyTorch wheel.)")
    else:
        L.append(f"- nvidia-smi: {smi.get('note')}")
    L += ["", "## Packages"] + [f"- {k}: {v if v else 'NOT INSTALLED'}" for k, v in info["packages"].items()]
    if info["env"]:
        L += ["", "## Relevant environment variables"] + [f"- {k}={v}" for k, v in info["env"].items()]
    L += ["", "## Detected problems"] + ([f"- {d}" for d in info["diagnosis"]] or ["- none detected (this does not guarantee a model will run)"])
    if t.get("cuda_available") and t.get("devices"):
        total = t["devices"][0]["total_memory_gb"]
        L += ["", f"## Rough fit estimate for {total} GB VRAM (ESTIMATES from parameter count, not measurements)",
              "| candidate | est. VRAM (GB) | verdict |", "|---|---|---|"]
        for label, p, dt, q in CANDIDATES:
            e = estimate_vram_gb(p, dt, q)
            L.append(f"| {label} | {e:.1f} | {'should fit' if e <= total - 1.0 else 'will not fit'} (budget {total - 1.0:.1f}) |")
    L += ["", "## Fill in after the smoke test (copy from results/smoke/*.json)",
          "| item | value |", "|---|---|", "| model / quantization | |", "| load time (s) | |", "| VRAM after load (GB) | |",
          "| peak VRAM during inference (GB) | |", "| caption latency warm (s) | |", "| detailed-description latency (s) | |",
          "| tokens/s | |", "| errors | |", "| did the caption describe the image correctly? (your judgement) | |", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "hardware" / "hardware_report"), help="output path stem (no extension)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    info = collect()
    stem = Path(a.out)
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    md = render_md(info)
    stem.with_suffix(".md").write_text(md, encoding="utf-8")
    if not a.quiet:
        print(md)
        print(f"\nSaved: {stem.with_suffix('.json')}\n       {stem.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
