"""Reproducibly sample one blinded Phase 29 review batch and repeat subset."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl


def stable_order(seed: int, value: str) -> str:
    return hashlib.sha256(f"phase29-single-review:{seed}:{value}".encode("utf-8")).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path,
                        default=Path("research/TAVCI_Deep_Learning/data/phase28_openimages"))
    parser.add_argument("--source-families", type=int, default=50)
    parser.add_argument("--claims", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2901)
    parser.add_argument("--caption-model-id")
    args = parser.parse_args()
    if args.source_families < 1 or args.claims < 1 or args.repeats < 0:
        parser.error("source-families and claims must be positive; repeats cannot be negative")
    rows = read_jsonl(args.features)
    if args.caption_model_id:
        rows = [row for row in rows if row.get("caption_model_id") == args.caption_model_id]
    keyed = {}
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        key = (str(row.get("source_image_id", "")), str(row.get("claim_id", "")))
        if not all(key) or key in keyed:
            parser.error("feature rows must have unique non-empty source image and claim IDs")
        keyed[key] = row
        grouped[str(row.get("image_family") or key[0])].append(row)
    eligible_families = [family for family, claims in grouped.items() if claims]
    eligible_families.sort(key=lambda family: stable_order(args.seed, family))
    chosen_families = eligible_families[:args.source_families]
    if len(chosen_families) < args.source_families:
        parser.error(f"only {len(chosen_families)} source families have feature rows; requested {args.source_families}")
    per_family, remainder = divmod(args.claims, len(chosen_families))
    selected = []
    remaining_claims = []
    for position, family in enumerate(chosen_families):
        candidates = sorted(grouped[family], key=lambda row: stable_order(
            args.seed, f"{row['source_image_id']}:{row['claim_id']}"))
        take = per_family + int(position < remainder)
        selected.extend(candidates[:take])
        remaining_claims.extend(candidates[take:])
    if len(selected) < args.claims:
        remaining_claims.sort(key=lambda row: stable_order(
            args.seed, f"overflow:{row['source_image_id']}:{row['claim_id']}"))
        selected.extend(remaining_claims[:args.claims - len(selected)])
    if len(selected) != args.claims:
        parser.error(f"requested {args.claims} claims, but selected {len(selected)} across chosen families; reduce claims or increase available per-family data")
    rng = random.Random(args.seed)
    rng.shuffle(selected)
    image_root = args.data_root.resolve()
    batch = []
    for index, row in enumerate(selected, 1):
        source_id, claim_id = str(row["source_image_id"]), str(row["claim_id"])
        image_path = (image_root / str(row["image_path"])).resolve()
        if image_root not in image_path.parents or not image_path.is_file():
            parser.error(f"review image is missing or unsafe for {source_id}: {row.get('image_path')}")
        batch.append({"review_item_id": f"{source_id}:{claim_id}:primary", "source_image_id": source_id,
                      "claim_id": claim_id, "claim_text": str(row["claim_text"]),
                      "image_family": str(row.get("image_family") or source_id),
                      "review_image_path": str(image_path), "caption_model_id": row.get("caption_model_id"),
                      "repeat_parent_review_item_id": None, "review_order": index})
    repeated = rng.sample(batch, min(args.repeats, len(batch))) if batch else []
    for index, row in enumerate(repeated, len(batch) + 1):
        batch.append({**row, "review_item_id": f"{row['review_item_id']}:repeat",
                      "repeat_parent_review_item_id": row["review_item_id"], "review_order": index})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in batch),
                           encoding="utf-8")
    provenance = {"schema": "tavci-phase29-single-researcher-batch-v1", "seed": args.seed,
                  "source_families_requested": args.source_families, "source_families_selected": len(chosen_families),
                  "primary_claims": len(selected), "repeated_items": len(repeated), "total_review_items": len(batch),
                  "blind_fields_excluded": ["features", "legacy_tavci_priority", "CRN scores", "benchmark labels"],
                  "randomization": "SHA256 family/claim ordering and Python Random(seed) final order",
                  "feature_manifest_sha256": hashlib.sha256(args.features.resolve().read_bytes()).hexdigest(),
                  "caption_model_filter": args.caption_model_id}
    provenance_path = args.output.with_suffix(args.output.suffix + ".provenance.json")
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "provenance": str(provenance_path), **provenance}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
