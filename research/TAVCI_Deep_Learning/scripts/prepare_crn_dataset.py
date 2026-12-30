from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl, split_group
from research.TAVCI_Deep_Learning.features import FEATURE_SCHEMA, features_to_array


POSITIVE = {"incorrect", "contradicted_unsupported", "unsupported"}
NEGATIVE = {"correct", "supported"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Join pre-inspection CRN features with reviewed claim labels.")
    parser.add_argument("--features", required=True, type=Path,
                        help="JSONL rows with claim_id, source_image_id, image_family, features.")
    parser.add_argument("--labels", required=True, type=Path,
                        help="Reviewed CSV: source_image_id, claim_id, label, label_source.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--allow-synthetic-controls", action="store_true")
    args = parser.parse_args()
    feature_rows = read_jsonl(args.features)
    keyed = {}
    for row in feature_rows:
        key = (str(row.get("source_image_id", "")), str(row.get("claim_id", "")))
        if not all(key) or key in keyed:
            parser.error("feature rows must have unique non-empty image and claim IDs")
        features_to_array(row["features"]); keyed[key] = row
    output = []; unresolved = 0; ignored = 0; sources = set()
    with args.labels.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"source_image_id", "claim_id", "label", "label_source"}
        if not required.issubset(reader.fieldnames or []):
            parser.error("label CSV is missing required columns")
        seen = set()
        for label_row in reader:
            key = (label_row["source_image_id"].strip(), label_row["claim_id"].strip())
            if key in seen:
                parser.error(f"duplicate reviewed label for {key}")
            seen.add(key)
            feature = keyed.get(key)
            if feature is None:
                parser.error(f"no feature row for reviewed claim {key}")
            label = label_row["label"].strip().casefold()
            source = label_row["label_source"].strip()
            sources.add(source)
            if label in {"uncertain", "ambiguous", "not_assessable", "unresolved", "partial", ""}:
                unresolved += 1
                continue
            if source.casefold().startswith("synthetic") and not args.allow_synthetic_controls:
                parser.error("synthetic controls need --allow-synthetic-controls and remain separately labelled")
            if label in POSITIVE:
                binary = 1
            elif label in NEGATIVE:
                binary = 0
            else:
                parser.error(f"unknown binary claim label {label!r}")
            family = str(feature.get("image_family") or key[0])
            output.append({"feature_schema": FEATURE_SCHEMA, "source_image_id": key[0], "claim_id": key[1],
                           "image_family": family, "features": feature["features"], "label": binary,
                           "label_text": label, "label_source": source,
                           "caption_model_id": feature.get("caption_model_id"),
                           "claim_text": feature.get("claim_text"),
                           "claim_type": feature.get("claim_type"),
                           "legacy_tavci_priority": feature.get("legacy_tavci_priority"),
                           "dataset_kind": feature.get("dataset_kind", "unattested"),
                           "split": split_group(family, seed=args.seed,
                                                ratios=(0.60, 0.15, 0.10, 0.15))})
    if not output:
        parser.error("no determinate reviewed labels were available")
    # Reuse the same group assignment for all variants of an image family.
    split_ids: dict[str, str] = {}
    for row in output:
        prior = split_ids.setdefault(row["source_image_id"], row["split"])
        if prior != row["split"]:
            raise ValueError("one source image crossed splits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "determinate_rows": len(output), "unresolved_excluded": unresolved,
                      "label_sources": sorted(sources),
                      "split_counts": {s: sum(row["split"] == s for row in output)
                                       for s in ("train", "validation", "calibration", "test")},
                      "warning": "absence from an object dataset is never converted to an incorrect label"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
