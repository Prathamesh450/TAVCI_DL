"""Create a label-blind RePOPE subset from images with all cached caption views."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

VIEWS = {"original", "denoised", "sharpened", "brightness_contrast", "gamma"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--captions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    views_by_image: dict[str, set[str]] = {}
    for line in args.captions.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("model_id") != "HuggingFaceTB/SmolVLM-Instruct":
            raise ValueError("caption cache mixes model IDs")
        views_by_image.setdefault(str(row["source_image_id"]), set()).add(str(row["view"]))
    complete = {image_id for image_id, views in views_by_image.items() if views == VIEWS}
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    selected = [row for row in rows if row["source_image_id"] in complete]
    family_counts = {}
    for split in ("train", "validation", "calibration", "test"):
        part = [row for row in selected if row["split"] == split]
        family_counts[split] = {"families": len({r["image_family"] for r in part}), "rows": len(part),
                                "correct": sum(r["label"] == 0 for r in part),
                                "incorrect": sum(r["label"] == 1 for r in part)}
    if not all(family_counts[s]["families"] >= 10 for s in family_counts):
        parser.error("caption-complete subset lacks sufficient image-family support in one or more splits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected), encoding="utf-8")
    report = {
        "schema": "tavci-phase31-repope-caption-complete-subset-v1",
        "source_frozen_manifest": str(args.manifest),
        "source_captions": str(args.captions), "cached_caption_rows": sum(map(len, views_by_image.values())),
        "caption_model_id": "HuggingFaceTB/SmolVLM-Instruct", "views_required": sorted(VIEWS),
        "complete_image_families": len(complete), "feature_eligibility_filter_used_labels": False,
        "rows": len(selected), "split_counts": family_counts,
        "manifest": str(args.output), "manifest_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "limitation": "Only the first image families reached by the resumable caption collector are included. Their image IDs were ordered by the label-free image manifest, not sampled from the complete 500-family population. Results are exploratory and should be replicated on the full frozen RePOPE manifest.",
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
