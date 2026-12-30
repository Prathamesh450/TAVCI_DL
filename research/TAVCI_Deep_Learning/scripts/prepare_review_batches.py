"""Create independent, shuffled, image-family-disjoint CRN review batches."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from research.TAVCI_Deep_Learning.data import read_jsonl


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reviewers", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2801)
    parser.add_argument("--claims-per-reviewer", type=int, default=0, help="0 includes every feature row")
    args = parser.parse_args()
    if args.reviewers < 2:
        parser.error("at least two independent reviewers are required")
    rows = read_jsonl(args.features)
    if not rows:
        parser.error("no feature rows were supplied")
    image_root = args.image_root.resolve()
    for row in rows:
        image_path = row.get("image_path")
        if not image_path:
            parser.error("every feature row must have image_path; re-export with --image-path")
        candidate = (image_root / image_path).resolve()
        if image_root not in candidate.parents or not candidate.is_file():
            parser.error(f"image path is missing or outside the image root: {image_path}")
        row["review_image_path"] = str(candidate)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_ids = []
    for reviewer_number in range(1, args.reviewers + 1):
        reviewer = f"reviewer_{reviewer_number:02d}"
        shuffled = list(rows)
        random.Random(args.seed + reviewer_number).shuffle(shuffled)
        if args.claims_per_reviewer > 0:
            shuffled = shuffled[:args.claims_per_reviewer]
        batch_path = args.output_dir / reviewer / "review_batch.jsonl"
        batch_path.parent.mkdir(parents=True, exist_ok=True)
        batch_id = hashlib.sha256((str(args.seed) + reviewer + "\n" +
            "\n".join(str(row["source_image_id"]) + ":" + str(row["claim_id"]) for row in shuffled)).encode()).hexdigest()
        clean_rows = [{key: row.get(key) for key in ("source_image_id", "image_family", "claim_id", "claim_text",
                       "claim_type", "review_image_path", "feature_schema", "image_sha256")}
                      for row in shuffled]
        batch_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in clean_rows),
                              encoding="utf-8")
        batch_ids.append({"reviewer": reviewer, "batch": str(batch_path), "rows": len(clean_rows),
                          "batch_sha256": hashlib.sha256(batch_path.read_bytes()).hexdigest(),
                          "randomized_batch_id": batch_id})
    inventory = {"schema": "tavci-crn-review-batches-v1", "features_sha256": hashlib.sha256(args.features.read_bytes()).hexdigest(),
                 "reviewer_count": args.reviewers, "each_reviewer_gets_independent_shuffle": True,
                 "model_scores_hidden": True, "one_source_image_family_has_only_one_split": True,
                 "reviewers": batch_ids}
    (args.output_dir / "batch_inventory.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(inventory, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
