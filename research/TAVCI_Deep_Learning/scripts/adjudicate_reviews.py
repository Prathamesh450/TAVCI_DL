"""Merge blind reviewers and emit consensus labels plus unresolved disagreements."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviews", type=Path, nargs="+", required=True)
    parser.add_argument("--labels-output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path, required=True)
    parser.add_argument("--features", type=Path, help="Optional feature export used only to attach claim text/image path for visual adjudication.")
    parser.add_argument("--minimum-reviewers", type=int, default=2)
    args = parser.parse_args()
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    feature_context = {}
    if args.features:
        for feature in (json.loads(line) for line in args.features.read_text(encoding="utf-8").splitlines() if line.strip()):
            feature_context[(str(feature["source_image_id"]), str(feature["claim_id"]))] = {
                "claim_text": feature.get("claim_text"), "image_path": feature.get("image_path"),
                "image_family": feature.get("image_family")}
    for path in args.reviews:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                key = (row["source_image_id"].strip(), row["claim_id"].strip())
                grouped[key].append({**row, "review_file": str(path)})
    args.labels_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    determinate = []; unresolved = []
    for key, reviews in sorted(grouped.items()):
        reviewers = {row.get("annotator_id", "").strip() for row in reviews}
        values = {row.get("label", "").strip().casefold() for row in reviews}
        agreed = len(reviewers) >= args.minimum_reviewers and len(values) == 1
        label = next(iter(values)) if len(values) == 1 else "disagreement"
        record = {"source_image_id": key[0], "claim_id": key[1], "reviewer_count": len(reviewers),
                  "reviewers": sorted(reviewers), "labels": sorted(values), "reviews": reviews,
                  **feature_context.get(key, {})}
        if agreed and label in {"correct", "incorrect", "partial", "uncertain", "not_assessable"}:
            record["label"] = label
            record["label_source"] = "human_consensus" if label in {"correct", "incorrect"} else "human_consensus_unresolved"
            determinate.append(record)
        else:
            record["label"] = label if label else "uncertain"
            record["label_source"] = "human_disagreement_or_insufficient_reviews"
            unresolved.append(record)
    with args.labels_output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_image_id", "claim_id", "label", "label_source"])
        writer.writeheader()
        for row in determinate + unresolved:
            writer.writerow({key: row[key] for key in writer.fieldnames})
    args.audit_output.write_text(json.dumps({"schema": "tavci-claim-review-adjudication-v1",
        "minimum_reviewers": args.minimum_reviewers, "input_review_files": [str(path) for path in args.reviews],
        "determinate_consensus": len([row for row in determinate if row["label_source"] == "human_consensus"]),
        "unresolved_consensus": len(determinate) - len([row for row in determinate if row["label_source"] == "human_consensus"]),
        "disagreements_or_insufficient_reviews": len(unresolved), "records": determinate + unresolved},
        indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"labels_output": str(args.labels_output), "audit_output": str(args.audit_output),
                      "determinate_consensus": sum(row["label_source"] == "human_consensus" for row in determinate),
                      "unresolved": len(determinate) - sum(row["label_source"] == "human_consensus" for row in determinate) + len(unresolved)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
