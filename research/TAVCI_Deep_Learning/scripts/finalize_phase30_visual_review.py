"""Validate Phase 30 visual decisions and build the annotation and audit artifacts."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


LABELS = {"correct", "incorrect", "uncertain", "not_assessable"}
ANNOTATOR_ID = "ai_visual_annotator_phase30"
OWNER_ID = "CS24B1046"
MODEL_ID = "OpenAI GPT-6 multimodal visual review"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                    encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--crn-labels-csv", type=Path, required=True)
    parser.add_argument("--integrity-report", type=Path, required=True)
    parser.add_argument("--human-audit-batch", type=Path, required=True)
    parser.add_argument("--audit-size", type=int, default=30)
    parser.add_argument("--audit-seed", type=int, default=3030)
    args = parser.parse_args()

    batch = jsonl(args.batch)
    mapping_root = json.loads(args.mapping.read_text(encoding="utf-8"))
    items = mapping_root["items"]
    decisions = jsonl(args.decisions)
    by_number: dict[int, dict] = {}
    for decision in decisions:
        number = int(decision["visual_item_number"])
        if number in by_number:
            parser.error(f"duplicate visual decision for item number {number}")
        by_number[number] = decision
    if len(items) != len(batch) or len({str(row["review_item_id"]) for row in items}) != len(items):
        parser.error("mapping is incomplete or contains duplicate review item IDs")
    if set(by_number) != {int(row["visual_item_number"]) for row in items}:
        parser.error("decisions do not exactly cover the shuffled visual review mapping")
    batch_ids = {str(row["review_item_id"]) for row in batch}
    if batch_ids != {str(row["review_item_id"]) for row in items}:
        parser.error("visual review mapping does not match the source batch")

    now = datetime.now(timezone.utc).isoformat()
    batch_sha = hashlib.sha256(args.batch.read_bytes()).hexdigest()
    annotations = []
    for item in items:
        decision = by_number[int(item["visual_item_number"])]
        label = str(decision["label"]).casefold()
        evidence = str(decision.get("evidence_description", "")).strip()
        if label not in LABELS or not evidence:
            parser.error(f"invalid label or missing evidence for {item['review_item_id']}")
        annotations.append({
            "schema": "tavci-phase30-ai-visual-annotation-v1",
            "review_item_id": str(item["review_item_id"]),
            "repeat_parent_review_item_id": item.get("repeat_parent_review_item_id"),
            "source_image_id": str(item["source_image_id"]),
            "claim_id": str(item["claim_id"]),
            "image_family": str(item.get("image_family") or item["source_image_id"]),
            "label": label,
            "label_source": ANNOTATOR_ID,
            "annotator_id": ANNOTATOR_ID,
            "project_owner_id": OWNER_ID,
            "visual_model_id": MODEL_ID,
            "method": "direct visual inspection of original image and claim text only",
            "evidence_description": evidence,
            "reviewed_at_utc": now,
            "source_batch_sha256": batch_sha,
        })
    write_jsonl(args.annotations, annotations)

    # Only unique primary claims enter weak-supervision training. Repeat checks stay out.
    batch_by_id = {str(row["review_item_id"]): row for row in batch}
    primary = [row for row in annotations if not row.get("repeat_parent_review_item_id")]
    determinate_primary = [row for row in primary if row["label"] in {"correct", "incorrect"}]
    args.crn_labels_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.crn_labels_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_image_id", "claim_id", "label", "label_source"])
        writer.writeheader()
        for row in determinate_primary:
            writer.writerow({"source_image_id": row["source_image_id"], "claim_id": row["claim_id"],
                             "label": row["label"], "label_source": ANNOTATOR_ID})

    ann_by_id = {row["review_item_id"]: row for row in annotations}
    repeat_pairs = [(ann_by_id[str(row["repeat_parent_review_item_id"])]["label"], row["label"])
                    for row in annotations if row.get("repeat_parent_review_item_id")]
    repeat_agreement = (sum(a == b for a, b in repeat_pairs) / len(repeat_pairs)) if repeat_pairs else None
    label_counts = Counter(row["label"] for row in annotations)
    evidence_lengths = [len(row["evidence_description"]) for row in annotations]
    report = {
        "schema": "tavci-phase30-visual-annotation-integrity-v1",
        "source_batch": str(args.batch), "source_batch_sha256": batch_sha,
        "batch_items": len(batch), "saved_items": len(annotations),
        "coverage_fraction": len(annotations) / max(1, len(batch)),
        "primary_claim_items": len(primary), "repeat_items": len(repeat_pairs),
        "unique_review_item_ids": len(ann_by_id),
        "unique_primary_image_claim_pairs": len({(r["source_image_id"], r["claim_id"]) for r in primary}),
        "annotator_ids": sorted({r["annotator_id"] for r in annotations}),
        "project_owner_ids": sorted({r["project_owner_id"] for r in annotations}),
        "label_source": ANNOTATOR_ID, "visual_model_id": MODEL_ID,
        "label_counts_all_items": {label: label_counts.get(label, 0) for label in sorted(LABELS)},
        "primary_label_counts": dict(Counter(row["label"] for row in primary)),
        "evidence_nonempty_count": sum(bool(row["evidence_description"].strip()) for row in annotations),
        "evidence_mean_characters": round(sum(evidence_lengths) / len(evidence_lengths), 1) if evidence_lengths else 0,
        "repeat_exact_agreement_same_model_shuffled_review": repeat_agreement,
        "repeat_pairs_for_agreement": len(repeat_pairs),
        "repeat_agreement_interpretation": "intra-model repeat consistency only; not human agreement or independent-model agreement",
        "crn_weak_supervision": {
            "primary_determinate_items": len(determinate_primary),
            "primary_uncertain_or_not_assessable_excluded": len(primary) - len(determinate_primary),
            "repeat_items_excluded": len(repeat_pairs),
            "label_mapping": {"incorrect": 1, "correct": 0},
            "eligible_as_human_validated": False,
        },
    }
    args.integrity_report.parent.mkdir(parents=True, exist_ok=True)
    args.integrity_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    audit_pool = [dict(row) for row in batch if not row.get("repeat_parent_review_item_id")]
    if args.audit_size > len(audit_pool):
        parser.error("requested human audit size exceeds the primary claim pool")
    random.Random(args.audit_seed).shuffle(audit_pool)
    audit_rows = []
    for position, row in enumerate(audit_pool[:args.audit_size], 1):
        audit_rows.append({"audit_item_number": position, "review_item_id": str(row["review_item_id"]),
                           "source_image_id": str(row["source_image_id"]), "claim_id": str(row["claim_id"]),
                           "image_family": str(row.get("image_family") or row["source_image_id"]),
                           "claim_text": str(row["claim_text"]), "review_image_path": str(row["review_image_path"]),
                           "audit_prompt": "Inspect only the original image and decide whether the complete claim is correct, incorrect, uncertain, or not assessable. Write brief visible evidence."})
    write_jsonl(args.human_audit_batch, audit_rows)
    print(json.dumps({**report, "annotation_file": str(args.annotations),
                      "crn_labels_csv": str(args.crn_labels_csv),
                      "human_audit_batch": str(args.human_audit_batch),
                      "human_audit_size": len(audit_rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
