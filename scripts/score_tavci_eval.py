"""Score human annotations against A-H predictions; caption and target ranking are separate."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.tavci_evaluation import load_jsonl, normalize_truth, score_conditions
from src.tavci_protocol import PROVENANCE_FIELDS


_FINAL_STATUSES = {"agreement", "adjudicated"}
_FINAL_TRUTHS = {"supported", "contradicted_unsupported", "ambiguous", "not_assessable"}


def _normalise_yes_no(value: str) -> str:
    return str(value or "").strip().lower()


def load_annotations(path: str | Path) -> list[dict]:
    """Load final human labels, collapsing preserved annotator rows safely.

    New guide-format CSVs can contain multiple independent annotator rows per
    image/claim. They are scoreable only when an explicit agreement/adjudication
    result is present. Raw disagreement or missing adjudication becomes
    ``unresolved`` and therefore makes selected image-level scores incomplete.
    Legacy one-row CSV/JSONL schemas remain accepted for historical reports.
    Omission-inventory rows are intentionally excluded from eligible-claim scoring.
    """
    path = Path(path)
    if path.suffix.lower() != ".csv":
        rows = load_jsonl(path)
        for row in rows:
            row["truth"] = normalize_truth(row.get("truth"))
        return rows

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        uses_adjudication_schema = bool({"adjudicated_truth", "adjudication_status", "record_type"} & fieldnames)
        raw_rows = list(reader)

    if not uses_adjudication_schema:
        rows = []
        for row in raw_rows:
            if not row.get("image_id") or not row.get("claim_id"):
                continue
            for key in ("important_object", "omitted_important_object"):
                if key in row:
                    row[key] = _normalise_yes_no(row[key]) in {"1", "true", "yes", "y"}
            row["kind"] = row.get("kind") or row.get("claim_type") or "unspecified"
            row["truth"] = normalize_truth(row.get("truth"))
            rows.append(row)
        return rows

    grouped: dict[tuple[str, str], list[dict]] = {}
    for row in raw_rows:
        if not row.get("image_id"):
            continue
        record_type = _normalise_yes_no(row.get("record_type"))
        if record_type == "omission_fact":
            continue
        if record_type not in {"", "eligible_claim"}:
            raise ValueError(f"unknown annotation record_type {record_type!r}")
        if not row.get("claim_id"):
            continue
        grouped.setdefault((str(row["image_id"]), str(row["claim_id"])), []).append(row)

    final_rows: list[dict] = []
    for (image_id, claim_id), group in sorted(grouped.items()):
        for field in (*PROVENANCE_FIELDS, "transformed_only", "supported_and_missing_from_original_caption",
                      "annotation_task_id", "run_hash", "run_uuid", "freeze_id", "freeze_sha256"):
            values={str(row.get(field) or "").strip() for row in group if str(row.get(field) or "").strip()}
            if len(values)>1:
                raise ValueError(f"conflicting {field} for annotation {image_id!r}/{claim_id!r}: {sorted(values)}")
        image_hashes = {str(row.get("image_sha256") or "").strip().lower()
                        for row in group if row.get("image_sha256")}
        if len(image_hashes) > 1:
            raise ValueError(f"conflicting image_sha256 for annotation {image_id!r}/{claim_id!r}")

        locked = []
        for row in group:
            status = _normalise_yes_no(row.get("adjudication_status"))
            adjudicated = normalize_truth(row.get("adjudicated_truth"))
            if status in _FINAL_STATUSES and adjudicated in _FINAL_TRUTHS:
                locked.append(adjudicated)
        unique_locked = set(locked)
        if len(unique_locked) > 1:
            raise ValueError(f"conflicting final adjudicated truths for {image_id!r}/{claim_id!r}: {sorted(unique_locked)}")
        truth = next(iter(unique_locked)) if unique_locked else "unresolved"

        # Preserve the original annotator rows elsewhere; this compact record is
        # a scoring view with one final label per image/claim.
        representative = next((row for row in group
                                if _normalise_yes_no(row.get("adjudication_status")) in _FINAL_STATUSES
                                and normalize_truth(row.get("adjudicated_truth")) in _FINAL_TRUTHS), group[0])
        final = dict(representative)
        final.update({"image_id": image_id, "claim_id": claim_id, "truth": truth,
                      "kind": representative.get("kind") or representative.get("claim_type") or "unspecified",
                      "image_sha256": next(iter(image_hashes), ""),
                      "adjudication_status": "final" if truth in _FINAL_TRUTHS else "unresolved"})
        manager_values = {_normalise_yes_no(row.get("supported_and_missing_from_original_caption"))
                          for row in group
                          if _normalise_yes_no(row.get("supported_and_missing_from_original_caption"))}
        if len(manager_values) > 1:
            raise ValueError(f"conflicting supported-and-missing provenance for {image_id!r}/{claim_id!r}: {sorted(manager_values)}")
        final["supported_and_missing_from_original_caption"] = next(iter(manager_values), "")
        final_rows.append(final)
    return final_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", help="Human-reviewed CSV template or JSONL annotation file")
    parser.add_argument("predictions", help="JSONL file with A-G and optional H system decisions and target records")
    parser.add_argument("--output", help="Optional path for machine-readable JSON results")
    parser.add_argument("--bootstrap-iterations", type=int, default=2000,
                        help="Image-level paired target-ranking bootstrap repetitions (default: 2000)")
    parser.add_argument("--bootstrap-seed", type=int, default=17,
                        help="Seed for reproducible image-level bootstrap resampling")
    parser.add_argument("--prospective", action="store_true",
                        help="Require complete v1.1 protocol/template/guide/analysis provenance plus run and freeze identity")
    args = parser.parse_args()
    if args.bootstrap_iterations < 1:
        parser.error("--bootstrap-iterations must be >= 1")
    result = score_conditions(load_annotations(args.annotations), load_jsonl(args.predictions),
                              bootstrap_iterations=args.bootstrap_iterations,
                              bootstrap_seed=args.bootstrap_seed,
                              require_protocol_provenance=args.prospective)
    encoded = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
