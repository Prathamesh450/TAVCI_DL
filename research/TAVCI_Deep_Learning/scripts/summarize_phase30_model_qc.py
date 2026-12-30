"""Compare two AI visual review streams without treating either as ground truth."""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path


LABELS = ("correct", "incorrect", "uncertain", "not_assessable")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def kappa(pairs: list[tuple[str, str]]) -> float | None:
    if not pairs:
        return None
    left, right = [a for a, _ in pairs], [b for _, b in pairs]
    observed = sum(a == b for a, b in pairs) / len(pairs)
    n = len(pairs)
    expected = sum((left.count(label) / n) * (right.count(label) / n) for label in LABELS)
    return (observed - expected) / (1 - expected) if expected < 1 else (1.0 if observed == 1 else 0.0)


def stats(pairs: list[tuple[str, str]]) -> dict:
    confusion = {left: {right: 0 for right in LABELS} for left in LABELS}
    for a, b in pairs:
        confusion[a][b] += 1
    return {"n": len(pairs), "exact_agreement": sum(a == b for a, b in pairs) / len(pairs) if pairs else None,
            "cohen_kappa_four_labels": kappa(pairs), "confusion_matrix_primary_rows_qwen_columns": confusion}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--smol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3031)
    parser.add_argument("--random-count", type=int, default=30)
    args = parser.parse_args()
    batch = read_jsonl(args.batch)
    primary_rows = read_jsonl(args.primary)
    qwen_rows = read_jsonl(args.qwen)
    primary = {str(row["review_item_id"]): row for row in primary_rows}
    qwen = {str(row["review_item_id"]): row for row in qwen_rows}
    pairs = [(primary[key]["label"], row["label"]) for key, row in qwen.items() if key in primary]

    ordered_primary = [row for row in batch if not row.get("repeat_parent_review_item_id")]
    random.Random(args.seed).shuffle(ordered_primary)
    random_ids = {str(row["review_item_id"]) for row in ordered_primary[:args.random_count]}
    uncertain_ids = {str(row["review_item_id"]) for row in primary_rows
                     if not row.get("repeat_parent_review_item_id") and row["label"] == "uncertain"}
    repeat_ids = {str(row["review_item_id"]) for row in batch if row.get("repeat_parent_review_item_id")}
    sets = {"repeats": repeat_ids, "uncertain_primary": uncertain_ids,
            "random_primary": random_ids, "random_only_primary": random_ids - uncertain_ids,
            "all_primary_qc": (random_ids | uncertain_ids)}
    grouped = {}
    for name, ids in sets.items():
        group = [(primary[key]["label"], qwen[key]["label"]) for key in ids if key in primary and key in qwen]
        grouped[name] = stats(group)
    parent_pairs = []
    for row in batch:
        item_id = str(row["review_item_id"])
        parent_id = row.get("repeat_parent_review_item_id")
        if parent_id and item_id in qwen and str(parent_id) in primary:
            parent_pairs.append((primary[str(parent_id)]["label"], qwen[item_id]["label"]))
    valid_evidence = sum(bool(row.get("evidence_description")) and
                         "without a separate evidence" not in row.get("evidence_description", "") and
                         "did not return a parseable" not in row.get("evidence_description", "")
                         for row in qwen_rows)
    report = {
        "schema": "tavci-phase30-independent-vlm-qc-report-v1",
        "primary_annotator_id": "ai_visual_annotator_phase30",
        "second_annotator_id": qwen_rows[0].get("annotator_id") if qwen_rows else None,
        "second_model_id": qwen_rows[0].get("visual_model_id") if qwen_rows else None,
        "second_model_revision": qwen_rows[0].get("visual_model_revision") if qwen_rows else None,
        "selected_items": len(qwen_rows), "primary_qwen_label_counts": dict(Counter(r["label"] for r in primary.values())),
        "qwen_label_counts": dict(Counter(r["label"] for r in qwen_rows)),
        "qwen_evidence_nonfallback_count": valid_evidence,
        "selection_counts": {name: len(ids) for name, ids in sets.items()},
        "overall_pairwise_ai_agreement": stats(pairs),
        "grouped_pairwise_ai_agreement": grouped,
        "qwen_repeat_vs_gpt_primary_parent": stats(parent_pairs),
        "interpretation": "AI-to-AI consistency only. No human gold labels were supplied; agreement is not accuracy or validation.",
        "smolvlm_attempt": None,
    }
    if args.smol and args.smol.is_file():
        smol_rows = read_jsonl(args.smol)
        report["smolvlm_attempt"] = {"items": len(smol_rows),
            "labels": dict(Counter(r["label"] for r in smol_rows)),
            "nonfallback_evidence": sum("without a separate evidence" not in r.get("evidence_description", "") and
                                         "did not return a usable" not in r.get("evidence_description", "")
                                         for r in smol_rows),
            "status": "uninformative label collapse; not used for agreement analysis"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
