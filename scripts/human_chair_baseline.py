#!/usr/bin/env python
"""Model-free experiment on REAL Flickr8k annotations: what does 'weak-ground-truth CHAIR' mean for human captions?

For each image, each human caption is scored against a weak ground truth built from the OTHER four references
(leave-one-out). Humans do not hallucinate on purpose, so any "hallucination" rate here is the FLOOR of the weak-GT
measure: annotators simply mention different objects. A system's weak-GT CHAIR must be read relative to this floor,
not to zero. Also reports claim-extraction statistics of the rule-based extractor on the same captions.

    python scripts/human_chair_baseline.py --num 1000
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CAPTIONS_DIR, IMAGES_DIR, RESULTS_DIR  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.claim_verifier import ClaimExtractor  # noqa: E402
from src.vision_metrics import bootstrap_ci, mentioned_classes, weak_ground_truth  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--num", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--captions-dir", type=Path, default=CAPTIONS_DIR)
    ap.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "human_chair_baseline")
    a = ap.parse_args()
    samples = [s for s in ev.subsample(ev.load_flickr8k(a.captions_dir, a.images_dir, a.split), a.num, a.seed) if len(s.references) >= 5]
    if not samples:
        sys.exit("no Flickr8k images with 5 references; run scripts/prepare_dataset.py")
    n_m = n_h = 0
    has_h, per_caption_mentions = [], []
    kinds, n_claims = Counter(), []
    ex = ClaimExtractor()
    for s in samples:
        refs = s.references[:5]
        for r in range(5):
            others = [c for j, c in enumerate(refs) if j != r]
            gt = weak_ground_truth(others)
            ms = mentioned_classes(refs[r], strict=True)
            hall = [m for m in ms if m not in gt]
            n_m += len(ms)
            n_h += len(hall)
            has_h.append(float(bool(hall)))
            per_caption_mentions.append(len(ms))
            cl = ex.extract(refs[r])
            n_claims.append(len(cl))
            kinds.update(c.kind for c in cl)
    res = {"n_images": len(samples), "n_captions": len(has_h), "gt_kind": "weak:leave-one-out reference captions (4 of 5)",
           "human_chair_i_floor": n_h / n_m if n_m else None, "human_chair_s_floor": float(np.mean(has_h)),
           "human_chair_s_ci95": bootstrap_ci(has_h)[1:], "mean_coco_mentions_per_caption": float(np.mean(per_caption_mentions)),
           "claims_per_caption": float(np.mean(n_claims)), "claim_kinds": dict(kinds),
           "interpretation": ("Human captions are not hallucinations; this rate is how often one annotator names a COCO object that the "
                              "other four did not. A model's weak-GT CHAIR cannot be read as 'hallucination' unless it is compared with this floor."),
           "limits": "COCO-80 vocabulary only; English synonym list; extraction is rule-based and unaudited against human claim annotation; the bootstrap CI treats the 5 captions of an image as independent, so it is too narrow."}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "human_chair_baseline.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
