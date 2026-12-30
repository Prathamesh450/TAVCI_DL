#!/usr/bin/env python
"""Build a small annotated manifest from a public dataset. RUN THIS ON A MACHINE WITH INTERNET ACCESS.

The build sandbox could not reach the dataset hosts, so no public benchmark was run or downloaded there. This script writes
the manifest format read by ``compare_vision_models.py --manifest``. Needs ``pip install datasets``.

  python scripts/export_public_subset.py coco-objects --n 100 --out data/eval/coco_subset
  python scripts/export_public_subset.py vqa-like --hf-id <dataset id> --split validation --n 100 --image-col image \
         --question-col question --answer-col answers --out data/eval/vqa_subset

Dataset ids are YOUR choice (check the licence of each dataset); none is hard-coded as "verified" here. For COCO object ground
truth the script reads the official instance annotations through the dataset's own fields when available, else it refuses
rather than guessing labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    c = sub.add_parser("coco-objects")
    c.add_argument("--hf-id", default="", help="a HF dataset that exposes COCO instance categories per image")
    c.add_argument("--split", default="validation")
    c.add_argument("--n", type=int, default=100)
    c.add_argument("--image-col", default="image")
    c.add_argument("--objects-col", default="objects")
    c.add_argument("--out", type=Path, required=True)
    v = sub.add_parser("vqa-like")
    v.add_argument("--hf-id", required=True)
    v.add_argument("--split", default="validation")
    v.add_argument("--n", type=int, default=100)
    v.add_argument("--image-col", default="image")
    v.add_argument("--question-col", default="question")
    v.add_argument("--answer-col", default="answers")
    v.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets")
    if a.kind == "coco-objects" and not a.hf_id:
        sys.exit("pass --hf-id of a dataset with per-image COCO instance categories (e.g. one you trust); none is assumed.")
    ds = load_dataset(a.hf_id, split=a.split, streaming=True)
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, row in enumerate(ds):
        if i >= a.n:
            break
        name = f"{i:05d}.jpg"
        row[a.image_col].convert("RGB").save(a.out / name, quality=95)
        if a.kind == "coco-objects":
            objs = row[a.objects_col]
            cats = objs.get("category") if isinstance(objs, dict) else objs
            if cats is None:
                sys.exit(f"column {a.objects_col!r} has no 'category' list: cannot build ground truth; refusing to guess")
            lines.append({"id": f"{i:05d}", "image": name, "task": "caption", "objects": sorted({str(c) for c in cats})})
        else:
            ans = row[a.answer_col]
            ans = [x["answer"] if isinstance(x, dict) else str(x) for x in ans] if isinstance(ans, list) else [str(ans)]
            lines.append({"id": f"{i:05d}", "image": name, "task": "vqa", "question": row[a.question_col], "answers": ans})
    (a.out / "manifest.jsonl").write_text("\n".join(json.dumps(l) for l in lines))
    print(f"wrote {len(lines)} items to {a.out}/manifest.jsonl")
    if a.kind == "coco-objects":
        print("NOTE: category ids must be class NAMES matching src.vision_metrics.COCO_CLASSES; check the first lines of the manifest.")


if __name__ == "__main__":
    main()
