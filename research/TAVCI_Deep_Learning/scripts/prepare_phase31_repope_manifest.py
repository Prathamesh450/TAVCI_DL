"""Freeze a family-disjoint Phase 31 manifest from independently labelled RePOPE."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


SPLITS = ("train", "validation", "calibration", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--image-rows", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--lock-report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3101)
    args = parser.parse_args()

    feature_rows = [json.loads(line) for line in args.features.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_rows = [json.loads(line) for line in args.image_rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    with args.labels.open(encoding="utf-8-sig", newline="") as stream:
        labels = list(csv.DictReader(stream))
    by_key = {(row["source_image_id"], row["claim_id"]): row for row in labels}
    if len(by_key) != len(labels):
        parser.error("labels contain duplicate image/claim keys")

    rows = []
    for feature in feature_rows:
        key = (str(feature["source_image_id"]), str(feature["claim_id"]))
        label = by_key.get(key)
        if label is None:
            parser.error(f"feature row has no independent benchmark label: {key}")
        if label.get("label_source") != "repope_corrected_ground_truth":
            parser.error(f"unexpected label source for {key}: {label.get('label_source')}")
        if feature.get("ground_truth_label") is not None or feature.get("label_source") is not None:
            parser.error(f"feature extraction contains a target-label field for {key}")
        rows.append({
            "schema": "tavci-phase31-repope-supervised-v1",
            "source_dataset": "MM-Hallu/RePOPE corrected object-existence benchmark",
            "source_image_id": key[0], "image_family": str(feature.get("image_family") or key[0]),
            "source_image_sha256": feature.get("source_image_sha256"),
            "claim_id": key[1], "claim_text": str(feature["claim_text"]),
            "claim_type": str(feature.get("claim_type") or "object"),
            "feature_schema": feature["feature_schema"], "features": feature["features"],
            "label": 1 if label["label"] == "incorrect" else 0,
            "label_text": label["label"], "label_source": label["label_source"],
            "benchmark_answer": label["benchmark_answer"],
            "benchmark_categories": sorted(set(label["benchmark_category"].split(";"))),
            "benchmark_duplicate_count": int(label["benchmark_row_count_after_dedup"]),
            "legacy_tavci_priority": float(feature.get("legacy_tavci_priority", 0.0)),
            "dataset_kind": "public_benchmark_ground_truth_object_existence",
        })
    if len(rows) != 4779 or len({r["image_family"] for r in rows}) != 500:
        parser.error(f"expected the Phase 29 deduplicated 4,779 rows / 500 image families, got {len(rows)} / {len({r['image_family'] for r in rows})}")

    images = {}
    for record in image_rows:
        image_id = str(record["source_image_id"])
        candidate = {"source_image_id": image_id, "image_family": str(record.get("image_family") or image_id),
                     "image_path": str(record["image_path"]), "sha256": str(record["source_image_sha256"]),
                     "dataset": "MM-Hallu/RePOPE; MSCOCO 2014 image"}
        previous = images.get(image_id)
        if previous is not None and previous != candidate:
            parser.error(f"inconsistent source image metadata for {image_id}")
        images[image_id] = candidate
    if set(images) != {row["image_family"] for row in rows}:
        parser.error("source image rows do not exactly cover the 500 labelled image families")
    args.image_manifest.parent.mkdir(parents=True, exist_ok=True)
    image_order = sorted(images.values(), key=lambda row: row["source_image_id"])
    args.image_manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                                 for row in image_order), encoding="utf-8")

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["image_family"]].append(row)
    families = list(groups)
    random.Random(args.seed).shuffle(families)
    target_sizes = {"train": 300, "validation": 75, "calibration": 50, "test": 75}
    assignments = {}
    offset = 0
    for split in SPLITS:
        for family in families[offset:offset + target_sizes[split]]:
            assignments[family] = split
        offset += target_sizes[split]
    if offset != len(families):
        parser.error("split family allocation did not consume all image groups")
    for row in rows:
        row["split"] = assignments[row["image_family"]]
    rows.sort(key=lambda row: (row["split"], row["image_family"], row["claim_id"]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                           encoding="utf-8")
    split_counts = {}
    for split in SPLITS:
        part = [row for row in rows if row["split"] == split]
        split_counts[split] = {
            "families": len({row["image_family"] for row in part}), "rows": len(part),
            "correct": sum(row["label"] == 0 for row in part),
            "incorrect": sum(row["label"] == 1 for row in part),
            "incorrect_rate": sum(row["label"] == 1 for row in part) / max(1, len(part)),
        }
    if sum(v["families"] for v in split_counts.values()) != 500:
        parser.error("family split count mismatch")
    hash_value = sha256(args.output)
    report = {
        "schema": "tavci-phase31-frozen-split-v1", "dataset": "MM-Hallu/RePOPE",
        "split_seed": args.seed, "assignment": "300/75/50/75 image families; seeded family shuffle",
        "group_key": "image_family", "group_disjoint": True,
        "rows": len(rows), "families": len(families),
        "label_counts": dict(Counter("incorrect" if row["label"] else "correct" for row in rows)),
        "split_counts": split_counts,
        "phase31_manifest": str(args.output), "phase31_manifest_sha256": hash_value,
        "unique_image_manifest": str(args.image_manifest), "unique_image_manifest_rows": len(images),
        "unique_image_manifest_sha256": sha256(args.image_manifest),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "prior_dataset_use": "The same public RePOPE rows were explored in Phase 29 under a different frozen split; this Phase 31 split is new but not a never-seen project-level benchmark.",
        "task_scope": "yes/no object existence claims only; not natural-caption claims or broad hallucination categories",
        "label_source": "benchmark-provided corrected RePOPE labels; two-human-labeler consensus per release paper",
        "feature_label_leakage_check": "feature rows were required to have ground_truth_label=null and label_source=null before join",
    }
    args.lock_report.parent.mkdir(parents=True, exist_ok=True)
    args.lock_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
