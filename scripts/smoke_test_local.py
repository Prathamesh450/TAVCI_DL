#!/usr/bin/env python
"""FIRST REAL-INFERENCE SMOKE TEST for a local vision-language model.

Loads ONE primary VLM (default Qwen2.5-VL-3B-Instruct, 4-bit), loads ONE real image, and runs genuine inference twice (a concise
caption and a detailed description). No enhancement, no specialist models, no verifier, no scripted stand-ins. It records model
load time, inference latency, GPU VRAM before/after load and at peak, system RAM, model configuration and any error, and writes a
reproducible JSON report.

    python scripts/smoke_test_local.py --image C:\\path\\to\\photo.jpg
    python scripts/smoke_test_local.py --image photo.jpg --model Qwen/Qwen2.5-VL-3B-Instruct --quant 4bit
    python scripts/smoke_test_local.py --image photo.jpg --quant none --dtype bf16      # only if it fits (the script checks first)

``result_kind`` in the report is ``actual_inference`` only when the real model produced the text. If the model cannot be loaded the
report says ``unavailable`` and holds the reason. ``--plumbing-selftest`` runs the same code on a tiny RANDOM-weight model: it checks
the script, not any model, and the report is labelled ``plumbing_test_random_weights``.

Exit codes: 0 = real inference done, 1 = failed (error recorded), 2 = refused by the memory policy before loading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
CAPTION_PROMPT = "Describe this image in one concise sentence."
DETAIL_PROMPT = ("Describe this image in detail. Mention only what you can actually see, including any visible text. "
                 "If something is small, blurry or unclear, say so instead of guessing.")
SAMPLES = ROOT / "assets" / "samples"
SCHEMA_VERSION = 1


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _peak_rss_gb() -> Optional[float]:
    """Peak resident set of this process (OS-reported high-water mark)."""
    try:
        import psutil
        mi = psutil.Process().memory_info()
        peak = getattr(mi, "peak_wset", None)                     # Windows
        if peak:
            return round(peak / 1024 ** 3, 3)
    except Exception:  # noqa: BLE001
        pass
    try:
        import resource
        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss     # Linux: KiB (macOS: bytes)
        return round(kb * (1 if sys.platform == "darwin" else 1024) / 1024 ** 3, 3)
    except Exception:  # noqa: BLE001
        return None


def pick_image(arg: Optional[str]) -> Optional[Path]:
    if arg:
        return Path(arg).expanduser()
    found = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") and "synthetic" not in p.stem)
    return found[0] if found else None


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")[-60:]


def _plumbing_test_params_b(override: Optional[float]) -> float:
    """Conservative size estimate for the fixed random-weight test fixture.

    The fixture is deliberately tiny; inferring model size from its random temporary
    directory can misread a suffix such as ``84mtbc8b`` as an 8B checkpoint.
    This changes only the plumbing-test estimate, not any real model preflight.
    """
    return override if override is not None else 0.01


def run(args: argparse.Namespace) -> Dict[str, Any]:
    from src.gpu_memory import (CudaOOM, InsufficientMemory, MemoryMonitor, MemoryPolicy, MemoryPolicyError, QuantizationUnavailable,
                                estimate_vram_gb, params_from_id)
    from src.hardware_info import collect
    from src.vision_models import HFLocalVLM
    from src.vision_types import VLMUnavailable

    report: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "script": "scripts/smoke_test_local.py",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "command_line": " ".join(sys.argv),
        "status": "failed", "result_kind": "unavailable", "stage": "start", "error": None,
        "notes": ["Single primary VLM only: no enhancement, specialist detectors, OCR, or verifier were used.",
                  "Greedy decoding (do_sample=False), so repeated runs on the same image should give the same text."],
    }
    tmp_model_dir: Optional[Path] = None
    vlm = None
    try:
        # ---- model + image selection -------------------------------------------------------------
        model_id = args.model
        if args.plumbing_selftest:
            import tempfile
            from tests.support.tiny_vlm import build_tiny_qwen25vl
            tmp_model_dir = Path(tempfile.mkdtemp(prefix="eaic_tiny_")) / "tiny"
            build_tiny_qwen25vl(tmp_model_dir)
            model_id = str(tmp_model_dir)
            args.quant, args.dtype = "none", "fp32"
            args.allow_cpu = True
            args.params_b = _plumbing_test_params_b(args.params_b)
        random_weights = (Path(model_id) / "RANDOM_WEIGHTS_PLUMBING_ONLY.txt").exists() if Path(model_id).is_dir() else False
        img_path = pick_image(args.image)
        if img_path is None and args.plumbing_selftest:
            img_path = SAMPLES / "synthetic_scene.png"
        if img_path is None or not img_path.exists():
            raise FileNotFoundError(
                "No image to test. Pass one with --image (a real photo; JPG/PNG/WEBP). "
                f"Looked for: {img_path or SAMPLES}")
        from PIL import Image
        with Image.open(img_path) as im0:
            im0.load()
            image = im0.convert("RGB")
        report["image"] = {"path": str(img_path), "sha256": _sha256(img_path), "width": image.width, "height": image.height,
                           "kind": "synthetic (drawn by code)" if "synthetic" in img_path.stem else "user-supplied file"}
        quant = None if args.quant in ("none", "None", "") else args.quant
        vlm = HFLocalVLM(model_id, device=args.device, dtype=args.dtype, quantization=quant, max_pixels=args.max_pixels,
                         min_pixels=args.min_pixels, require_quantization=not args.allow_unquantized,
                         attn_implementation=args.attn or None, params_b=args.params_b)
        report["model_config"] = {"model_id": model_id, "device_requested": args.device, "dtype": args.dtype, "quantization": quant,
                                  "require_quantization": not args.allow_unquantized, "max_pixels": args.max_pixels,
                                  "min_pixels": args.min_pixels, "attn_implementation": args.attn or None,
                                  "max_new_tokens_caption": args.caption_tokens, "max_new_tokens_detail": args.detail_tokens,
                                  "random_weights": random_weights}

        # ---- environment ---------------------------------------------------------------------------
        report["stage"] = "environment"
        env = collect()
        report["environment"] = env
        mon = MemoryMonitor()
        cuda = mon.backend.has_cuda()
        device = vlm.device
        report["device_in_use"] = device
        if device != "cuda" and not args.allow_cpu:
            raise MemoryPolicyError(
                "CUDA is not available to PyTorch, so this would run on the CPU. A 3B model in fp32 needs ~14 GB of RAM and is very slow. "
                "Fix the GPU build of PyTorch (docs/WINDOWS_SETUP.md; run scripts/inspect_hardware.py) or pass --allow-cpu to proceed anyway.")

        # ---- pre-flight ----------------------------------------------------------------------------
        report["stage"] = "preflight"
        est = vlm.estimate_vram_gb()
        total = mon.backend.total()
        total_gb = round(total / 1024 ** 3, 2) if total else None
        budget = (total_gb - args.reserve_gb) if total_gb else None
        report["preflight"] = {"estimated_vram_gb": None if est is None else round(est, 2), "total_vram_gb": total_gb,
                               "budget_gb": budget, "reserve_gb": args.reserve_gb,
                               "note": "Estimate from parameter count; the measured values below are the ones that count."}
        if device == "cuda" and est is not None and budget is not None and est > budget and not args.force:
            raise InsufficientMemory(
                f"Estimated {est:.1f} GB for {model_id} ({quant or args.dtype}) exceeds the {budget:.1f} GB budget "
                f"({total_gb} GB VRAM - {args.reserve_gb} GB reserve). Use --quant 4bit, a smaller model, or --force to try anyway.")
        mon.snapshot("before_load")

        # ---- load ----------------------------------------------------------------------------------
        report["stage"] = "load"
        mon.reset_peak()
        t0 = time.perf_counter()
        load_info = vlm.load()
        if cuda:
            import torch
            torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        snap = mon.snapshot("after_load")
        peaks_load = mon.peaks()
        report["load"] = {"seconds": round(load_s, 2), "info": load_info, "peak_during_load": peaks_load,
                          "weights_footprint_gb": (round(snap.vram_allocated_gb - (mon.history[0].vram_allocated_gb or 0), 3)
                                                   if snap.vram_allocated_gb is not None else None)}

        # ---- inference -----------------------------------------------------------------------------
        def infer(label: str, prompt: str, max_new: int) -> Dict[str, Any]:
            mon.reset_peak()
            mon.snapshot(f"{label}:before")
            t = time.perf_counter()
            r = vlm.generate([image], prompt, max_tokens=max_new)
            if cuda:
                import torch
                torch.cuda.synchronize()
            dt = time.perf_counter() - t
            mon.snapshot(f"{label}:after")
            pk = mon.peaks()
            return {"label": label, "prompt": prompt, "text": r.text, "seconds": round(dt, 2), "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "tokens_per_second": round(r.output_tokens / dt, 2) if dt > 0 and r.output_tokens else None,
                    "hit_token_limit": bool(r.output_tokens and r.output_tokens >= max_new),
                    "peak_vram_allocated_gb": pk["peak_vram_allocated_gb"], "peak_vram_reserved_gb": pk["peak_vram_reserved_gb"]}

        report["stage"] = "inference"
        runs: List[Dict[str, Any]] = []
        runs.append(infer("caption_first_call", CAPTION_PROMPT, args.caption_tokens))       # includes one-off CUDA warm-up
        for i in range(args.repeat):
            runs.append(infer(f"caption_warm_{i + 1}", CAPTION_PROMPT, args.caption_tokens))
        runs.append(infer("detailed_description", DETAIL_PROMPT, args.detail_tokens))
        report["inference"] = runs
        report["captions"] = {"concise": runs[0]["text"], "detailed": runs[-1]["text"]}
        report["memory"] = {"cuda": cuda, "device": mon.backend.device_name(), "total_vram_gb": total_gb,
                            "vram_before_load_gb": mon.history[0].vram_allocated_gb, "vram_after_load_allocated_gb": snap.vram_allocated_gb,
                            "vram_after_load_reserved_gb": snap.vram_reserved_gb,
                            "peak_vram_allocated_during_inference_gb": max((r["peak_vram_allocated_gb"] or 0) for r in runs) if cuda else None,
                            "peak_vram_reserved_during_inference_gb": max((r["peak_vram_reserved_gb"] or 0) for r in runs) if cuda else None,
                            "ram_process_after_load_gb": snap.ram_process_gb, "ram_available_after_load_gb": snap.ram_available_gb,
                            "ram_process_peak_gb": _peak_rss_gb(), "snapshots": [s.to_dict() for s in mon.history]}
        report["status"] = "ok"
        report["result_kind"] = "plumbing_test_random_weights" if random_weights else "actual_inference"
        if random_weights:
            report["notes"].append("RANDOM-WEIGHT model: this checks the script/loader plumbing only. The text is meaningless.")
        else:
            report["notes"].append("Read the two captions yourself and judge them against the image; this script does not score quality.")
        report["stage"] = "done"
    except MemoryPolicyError as exc:
        report["status"] = "refused" if isinstance(exc, (InsufficientMemory, QuantizationUnavailable)) or "CUDA is not available" in str(exc) else "failed"
        report["result_kind"] = "unavailable"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": report["stage"]}
    except VLMUnavailable as exc:
        report["result_kind"] = "unavailable"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "stage": report["stage"], "traceback": traceback.format_exc()[-2500:]}
    except Exception as exc:  # noqa: BLE001
        oom = "out of memory" in str(exc).lower()
        report["result_kind"] = "unavailable"
        report["error"] = {"type": "CudaOOM" if oom else type(exc).__name__, "message": str(exc)[:1200], "stage": report["stage"],
                           "hint": ("CUDA ran out of memory. Close other GPU programs, lower --max-pixels (e.g. 401408), "
                                    "or use --quant 4bit." if oom else None), "traceback": traceback.format_exc()[-2500:]}
    finally:
        try:
            if vlm is not None:
                vlm.unload()
        except Exception:  # noqa: BLE001
            pass
        if tmp_model_dir is not None:
            import shutil
            shutil.rmtree(tmp_model_dir.parent, ignore_errors=True)
    report["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    report["platform"] = platform.platform()
    return report


def summarize(r: Dict[str, Any]) -> str:
    L = ["", "=" * 72, f"RESULT: {r['status'].upper()}   kind: {r['result_kind']}"]
    if r.get("error"):
        L += [f"ERROR at stage '{r['error'].get('stage')}': {r['error']['type']}: {r['error']['message']}"]
        if r["error"].get("hint"):
            L.append("HINT: " + r["error"]["hint"])
    if "load" in r:
        L.append(f"model load: {r['load']['seconds']} s   class: {r['load']['info'].get('class')}   "
                 f"quantization: {r['load']['info'].get('quantization_effective')}   dtype: {r['load']['info'].get('dtype')}")
        if r["load"]["info"].get("quant_note"):
            L.append("NOTE: " + r["load"]["info"]["quant_note"])
    m = r.get("memory")
    if m and m["cuda"]:
        L.append(f"VRAM allocated: before {m['vram_before_load_gb']} GB -> after load {m['vram_after_load_allocated_gb']} GB "
                 f"(reserved {m['vram_after_load_reserved_gb']}); inference peak allocated {m['peak_vram_allocated_during_inference_gb']} / "
                 f"reserved {m['peak_vram_reserved_during_inference_gb']} GB of {m['total_vram_gb']} GB")
    elif m:
        L.append("VRAM: not measured (no CUDA device in use)")
    if m:
        L.append(f"RAM: process {m['ram_process_after_load_gb']} GB after load, peak {m['ram_process_peak_gb']} GB; system available {m['ram_available_after_load_gb']} GB")
    for run in r.get("inference", []):
        L.append(f"  {run['label']:<22} {run['seconds']:>7} s  in={run['input_tokens']} out={run['output_tokens']}  {run['tokens_per_second']} tok/s")
    if r["status"] == "ok":
        L += ["", "CONCISE CAPTION:", "  " + r["captions"]["concise"], "", "DETAILED DESCRIPTION:", "  " + r["captions"]["detailed"].replace("\n", "\n  ")]
        for n in r["notes"]:
            if "RANDOM" in n or "Read the two" in n:
                L += ["", n]
    L.append("=" * 72)
    return "\n".join(L)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="path to a real image (JPG/PNG/WEBP). Recommended: one of your own photos.")
    ap.add_argument("--model", default=os.environ.get("EAIC_SMOKE_MODEL", DEFAULT_MODEL), help="HF repo id or local directory")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"], help="quantization (default 4bit; refused, not silently dropped, if unavailable)")
    ap.add_argument("--allow-unquantized", action="store_true", help="if quantization is unavailable, load full precision instead of refusing (recorded in the report)")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda when available)")
    ap.add_argument("--allow-cpu", action="store_true", help="permit CPU inference (slow; needs lots of RAM)")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28, help="image pixel budget (model-card default 1003520)")
    ap.add_argument("--min-pixels", type=int, default=256 * 28 * 28)
    ap.add_argument("--attn", default="", help="attention implementation override, e.g. sdpa | eager (default: library choice)")
    ap.add_argument("--caption-tokens", type=int, default=64)
    ap.add_argument("--detail-tokens", type=int, default=384)
    ap.add_argument("--repeat", type=int, default=2, help="extra warm caption runs for latency")
    ap.add_argument("--params-b", type=float, default=None, help="override parameter count (billions) used for the VRAM pre-flight estimate")
    ap.add_argument("--reserve-gb", type=float, default=1.0, help="VRAM kept free for the OS/display (pre-flight)")
    ap.add_argument("--force", action="store_true", help="skip the pre-flight memory refusal")
    ap.add_argument("--out", default=None, help="report path (default results/smoke/smoke_<model>_<time>.json)")
    ap.add_argument("--plumbing-selftest", action="store_true", help="test THIS SCRIPT on a tiny random-weight model (not a model test)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    # keep third-party progress bars from flooding the console, but still show download progress
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    report = run(args)
    out = Path(args.out) if args.out else ROOT / "results" / "smoke" / f"smoke_{_slug(args.model if not args.plumbing_selftest else 'plumbing')}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summarize(report))
    print(f"Report saved: {out}")
    if report["status"] == "ok":
        return 0
    return 2 if report["status"] == "refused" else 1


if __name__ == "__main__":
    raise SystemExit(main())
