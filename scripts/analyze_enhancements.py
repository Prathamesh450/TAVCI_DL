#!/usr/bin/env python
"""Model-free experiment: what do the DIP operators actually do to real photographs?

No neural network is used, so this runs anywhere (no Hugging Face access needed). For a
sample of dataset images it applies every enhancement operator (the four defaults plus
the alternative Gaussian-denoise and Laplacian-sharpen variants) and measures

* change of the image-quality indicators (brightness, contrast, sharpness, noise, clipping),
* the pixel-level *severity* score used by the selector, and PSNR w.r.t. the original,
* wall-clock processing time per operator.

It describes the *inputs* to the captioner, not caption quality (that needs BLIP/CLIP,
see ``scripts/run_evaluation.py``).

    python scripts/analyze_enhancements.py --split test --num 200
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CAPTIONS_DIR, IMAGES_DIR, RESULTS_DIR, CaptionConfig, EnhancementParams  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.image_enhancement import apply_enhancements, load_image, pil_to_rgb_array  # noqa: E402
from src.image_quality import compute_quality, enhancement_severity, psnr  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # optional
    def tqdm(x, **_):  # type: ignore
        return x

VARIANTS = {
    "denoised[nlm]": ("default", "denoised"),
    "denoised[gaussian]": ("alt", "denoised"),
    "sharpened[unsharp]": ("default", "sharpened"),
    "sharpened[laplacian]": ("alt", "sharpened"),
    "brightness_contrast": ("default", "brightness_contrast"),
    "gamma": ("default", "gamma"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--num", type=int, default=200, help="images to analyse (0 = all available)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--captions-dir", type=Path, default=CAPTIONS_DIR)
    ap.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--run-name", default="enhancement_analysis")
    args = ap.parse_args()

    samples = ev.subsample(ev.load_flickr8k(args.captions_dir, args.images_dir, args.split), args.num, args.seed)
    if not samples:
        sys.exit("No images found. Run `python scripts/prepare_dataset.py` first.")
    out = args.results_dir / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    default_p = EnhancementParams()
    alt_p = replace(default_p, denoise_method="gaussian", sharpen_method="laplacian")
    max_side = CaptionConfig().max_image_side  # same working resolution as the pipeline

    rows: List[Dict] = []
    for s in tqdm(samples, desc="images"):
        rgb = pil_to_rgb_array(load_image(s.image_path, max_side=max_side))
        q0 = compute_quality(rgb)
        res = {"default": apply_enhancements(rgb, default_p), "alt": apply_enhancements(rgb, alt_p)}
        for name, (cfg, key) in VARIANTS.items():
            r = res[cfg][key]
            q1 = compute_quality(r.image)
            rows.append({
                "image_id": s.image_id, "operator": name,
                "d_brightness": q1.mean_brightness - q0.mean_brightness,
                "d_contrast": q1.contrast - q0.contrast,
                "sharpness_ratio": (q1.sharpness + 1.0) / (q0.sharpness + 1.0),
                "noise_ratio": (q1.noise_sigma + 1e-6) / (q0.noise_sigma + 1e-6),
                "d_clipped_pct": 100.0 * (q1.clipped_fraction - q0.clipped_fraction),
                "severity": enhancement_severity(rgb, r.image),
                "psnr_db": psnr(rgb, r.image), "time_ms": r.time_ms,
                "orig_brightness": q0.mean_brightness, "orig_noise_sigma": q0.noise_sigma,
            })

    ev.write_results_csv(out / "per_image.csv", rows)

    summary = []
    for name in VARIANTS:
        sub = [r for r in rows if r["operator"] == name]

        def stat(col: str) -> Dict[str, float]:
            v = np.array([r[col] for r in sub], dtype=float)
            v = v[np.isfinite(v)]
            return {"mean": float(v.mean()), "median": float(np.median(v)), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95))}
        summary.append({
            "operator": name, "n_images": len(sub),
            **{col: stat(col) for col in ("d_brightness", "d_contrast", "sharpness_ratio", "noise_ratio",
                                           "d_clipped_pct", "severity", "psnr_db", "time_ms")},
            "pct_images_noise_reduced": 100.0 * float(np.mean([r["noise_ratio"] < 1.0 for r in sub])),
            "pct_images_sharpness_increased": 100.0 * float(np.mean([r["sharpness_ratio"] > 1.0 for r in sub])),
        })
    ev.dump_json({
        "experiment": "model-free enhancement analysis", "uses_neural_models": False,
        "dataset": "Flickr8k", "split": args.split, "n_images": len(samples), "seed": args.seed,
        "working_max_side_px": max_side, "default_params": default_p.__dict__,
        "alt_params": {"denoise_method": "gaussian", "sharpen_method": "laplacian"},
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "environment": {"python": platform.python_version(), "platform": platform.platform()},
        "summary": summary,
        "notes": ["Noise sigma is the Immerkaer estimate and over-estimates on textured images: use as a relative indicator.",
                  "Time is single-threaded wall-clock on the machine above."],
    }, out / "summary.json")
    ev.write_results_csv(out / "summary.csv", [
        {"operator": s["operator"], "n_images": s["n_images"],
         **{f"{c}_mean": s[c]["mean"] for c in ("d_brightness", "d_contrast", "sharpness_ratio", "noise_ratio",
                                                "d_clipped_pct", "severity", "psnr_db", "time_ms")},
         "pct_images_noise_reduced": s["pct_images_noise_reduced"],
         "pct_images_sharpness_increased": s["pct_images_sharpness_increased"]} for s in summary])

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(VARIANTS)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    for ax, col, title in zip(axes, ("severity", "psnr_db", "sharpness_ratio", "time_ms"),
                              ("Pixel-level severity (0-1)", "PSNR vs original (dB)",
                               "Sharpness ratio (Laplacian var.)", "Processing time (ms)")):
        data = [[r[col] for r in rows if r["operator"] == n and np.isfinite(r[col])] for n in names]
        ax.boxplot(data, tick_labels=names, showfliers=False)
        ax.set_title(title)
        if col in ("sharpness_ratio", "time_ms"):
            ax.set_yscale("log")
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8)
    fig.suptitle(f"Effect of DIP operators on Flickr8k {args.split} images (n={len(samples)}; no neural model involved)")
    fig.tight_layout()
    fig.savefig(out / "enhancement_effects.png", dpi=150)

    print(f"{'operator':22s} {'sev':>6s} {'PSNR':>7s} {'dBri':>6s} {'dCon':>6s} {'sharp x':>8s} {'noise x':>8s} {'ms':>7s}")
    for s in summary:
        print(f"{s['operator']:22s} {s['severity']['mean']:6.3f} {s['psnr_db']['mean']:7.2f} "
              f"{s['d_brightness']['mean']:+6.1f} {s['d_contrast']['mean']:+6.1f} "
              f"{s['sharpness_ratio']['median']:8.2f} {s['noise_ratio']['median']:8.2f} {s['time_ms']['mean']:7.1f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
