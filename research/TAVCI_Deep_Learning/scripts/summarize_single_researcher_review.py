"""Summarize Phase 29 solo labels and repeated-item consistency."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl


LABELS = ("correct", "incorrect", "uncertain", "not_assessable")


def kappa(left: list[str], right: list[str]) -> float | None:
    if not left:
        return None
    observed = sum(a == b for a, b in zip(left, right)) / len(left)
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum((left_counts[label] / len(left)) * (right_counts[label] / len(right)) for label in LABELS)
    return (observed - expected) / (1.0 - expected) if expected < 1 else (1.0 if observed == 1 else 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--crn-labels-csv", type=Path)
    args = parser.parse_args()
    batch = read_jsonl(args.batch)
    annotations = {str(row["review_item_id"]): row for row in read_jsonl(args.annotations)}
    unknown = set(annotations) - {str(row["review_item_id"]) for row in batch}
    if unknown:
        parser.error(f"annotation file contains items outside this batch: {sorted(unknown)[:5]}")
    labels = {}
    for item_id, row in annotations.items():
        label = str(row.get("label", "")).casefold()
        if label not in LABELS:
            parser.error(f"unsupported label for {item_id}: {label!r}")
        labels[item_id] = label
    repeat_pairs = []
    for row in batch:
        parent = row.get("repeat_parent_review_item_id")
        item_id = str(row["review_item_id"])
        if parent and str(parent) in labels and item_id in labels:
            repeat_pairs.append((labels[str(parent)], labels[item_id]))
    repeat_left = [left for left, _ in repeat_pairs]
    repeat_right = [right for _, right in repeat_pairs]
    determinate_pairs = [(left, right) for left, right in repeat_pairs
                         if left in {"correct", "incorrect"} and right in {"correct", "incorrect"}]
    review_by_item = {str(row["review_item_id"]): row for row in batch}
    primary_annotations = []
    for item_id, label in labels.items():
        source = review_by_item[item_id]
        if source.get("repeat_parent_review_item_id"):
            continue
        primary_annotations.append((source, annotations[item_id], label))
    determinate = [(source, annotation, label) for source, annotation, label in primary_annotations
                   if label in {"correct", "incorrect"}]
    result = {"schema": "tavci-phase29-single-researcher-review-metrics-v1",
              "batch_items": len(batch), "saved_items": len(annotations),
              "primary_claims_saved": len(primary_annotations),
              "determinate_primary_claims": len(determinate),
              "unresolved_or_not_assessable_primary_claims": len(primary_annotations) - len(determinate),
              "primary_label_counts": dict(Counter(label for _, _, label in primary_annotations)),
              "repeat_pairs_saved": len(repeat_pairs),
              "repeat_exact_agreement": (sum(left == right for left, right in repeat_pairs) / len(repeat_pairs)
                                         if repeat_pairs else None),
              "repeat_cohen_kappa_four_labels": kappa(repeat_left, repeat_right),
              "repeat_determinate_pairs": len(determinate_pairs),
              "repeat_determinate_agreement": (sum(left == right for left, right in determinate_pairs) /
                                               len(determinate_pairs) if determinate_pairs else None),
              "label_protocol": "single researcher; repeated random subset estimates intra-annotator consistency; it is not inter-annotator agreement",
              "crn_binary_target": "incorrect maps to 1; correct maps to 0; uncertain/not_assessable are excluded"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.crn_labels_csv:
        args.crn_labels_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.crn_labels_csv.open("w", newline="", encoding="utf-8") as stream:
            fieldnames = ["source_image_id", "claim_id", "label", "label_source"]
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            for source, annotation, label in determinate:
                writer.writerow({"source_image_id": source["source_image_id"], "claim_id": source["claim_id"],
                                 "label": label, "label_source": annotation.get("label_source",
                                     "human_single_researcher_phase29")})
    print(json.dumps({**result, "output": str(args.output),
                      "crn_labels_csv": str(args.crn_labels_csv) if args.crn_labels_csv else None}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
