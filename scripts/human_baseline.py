#!/usr/bin/env python
"""Human-caption baseline: score each human caption against the *other* references.

Model-free sanity check of the metric stack (BLEU-1/4, METEOR, ROUGE-L, CIDEr) on real
Flickr8k data, and a reference point for reading model scores. Each image has 5 human
captions; in rotation r the r-th caption plays the "system" and the remaining four are the
references. Scores are averaged over the five rotations.

Caveat: systems are scored against FIVE references in ``run_evaluation.py`` while the
human baseline only has FOUR, so it is slightly pessimistic relative to a system score.

    python scripts/human_baseline.py --split test --num 500
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CAPTIONS_DIR, IMAGES_DIR, RESULTS_DIR  # noqa: E402
from src import evaluation as ev  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--num", type=int, default=500, help="images (0 = all available)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--captions-dir", type=Path, default=CAPTIONS_DIR)
    ap.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    ap.add_argument("--run-name", default="human_baseline")
    args = ap.parse_args()

    samples = [s for s in ev.subsample(ev.load_flickr8k(args.captions_dir, args.images_dir, args.split),
                                       args.num, args.seed) if len(s.references) >= 5]
    if not samples:
        sys.exit("No images with 5 references found. Run `python scripts/prepare_dataset.py` first.")
    out = args.results_dir / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    per_rotation, unavailable = [], {}
    for r in range(5):
        preds = {s.image_id: s.references[r] for s in samples}
        refs = {s.image_id: [c for j, c in enumerate(s.references[:5]) if j != r] for s in samples}
        m = ev.compute_metrics(preds, refs)
        per_rotation.append({"rotation": r, **{k: m.corpus.get(k) for k in ev.METRIC_NAMES}})
        unavailable.update(m.unavailable)
        print(f"rotation {r}: " + " ".join(f"{k}={m.corpus[k]:.3f}" if m.corpus.get(k) is not None else f"{k}=n/a"
                                             for k in ev.METRIC_NAMES))
    mean = {k: (float(np.mean([p[k] for p in per_rotation])) if all(p[k] is not None for p in per_rotation) else None)
            for k in ev.METRIC_NAMES}
    std = {k: (float(np.std([p[k] for p in per_rotation], ddof=1)) if mean[k] is not None else None)
           for k in ev.METRIC_NAMES}
    ev.write_results_csv(out / "human_baseline.csv", per_rotation + [{"rotation": "mean", **mean}])
    ev.dump_json({"experiment": "human leave-one-out baseline", "uses_neural_models": False,
                  "dataset": "Flickr8k", "split": args.split, "n_images": len(samples), "seed": args.seed,
                  "references_per_image_used": 4, "mean_over_rotations": mean, "std_over_rotations": std,
                  "per_rotation": per_rotation, "unavailable_metrics": unavailable,
                  "notes": ["Human caption scored against 4 other references (systems get 5).",
                            "CIDEr document frequencies are computed from the evaluated subset only."]},
                 out / "human_baseline.json")
    print("\nMEAN over rotations: " + " ".join(f"{k}={v:.3f}" if v is not None else f"{k}=n/a" for k, v in mean.items()))
    if unavailable:
        print("unavailable:", unavailable)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
