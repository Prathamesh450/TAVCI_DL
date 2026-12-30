from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl, measured_benefit
from research.TAVCI_Deep_Learning.models import ENHANCEMENTS


def main() -> int:
    parser = argparse.ArgumentParser(description="Attach measured object-F1/CLIP deltas; no proxy labels are invented.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--measurements", required=True, type=Path,
                        help="CSV columns: sample_id,view,object_f1,clip_similarity; include input + four enhancements.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--include-only-complete-benefits", action="store_true",
                        help="Keep only samples with input and all four independently measured enhancement views.")
    args = parser.parse_args()
    scores: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    if args.measurements.suffix.lower() == ".jsonl":
        measurement_rows = [json.loads(line) for line in args.measurements.read_text(encoding="utf-8").splitlines() if line.strip()]
        for row in measurement_rows:
            sample_id = str(row.get("sample_id", row.get("source_image_id", ""))).strip()
            view = str(row["view"]).strip()
            if view not in {"input", *ENHANCEMENTS}:
                parser.error(f"unknown measurement view {view!r}")
            if view in scores[sample_id]:
                parser.error(f"duplicate measurement for {sample_id}/{view}")
            scores[sample_id][view] = (float(row["object_f1"]), float(row["clip_similarity"]))
    else:
        with args.measurements.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            required = {"sample_id", "view", "object_f1", "clip_similarity"}
            if not required.issubset(reader.fieldnames or []):
                parser.error("measurement CSV is missing required columns")
            for row in reader:
                sample_id, view = row["sample_id"].strip(), row["view"].strip()
                if view not in {"input", *ENHANCEMENTS}:
                    parser.error(f"unknown measurement view {view!r}")
                if view in scores[sample_id]:
                    parser.error(f"duplicate measurement for {sample_id}/{view}")
                scores[sample_id][view] = (float(row["object_f1"]), float(row["clip_similarity"]))
    rows = read_jsonl(args.manifest); labelled = 0; complete_rows = 0
    for row in rows:
        by_view = scores.get(row["sample_id"], {})
        if "input" not in by_view:
            row["enhancement_benefits"] = {}
            row["benefit_label_source"] = None
            continue
        before_f1, before_clip = by_view["input"]
        benefits = {}
        for operator in ENHANCEMENTS:
            if operator in by_view:
                after_f1, after_clip = by_view[operator]
                benefits[operator] = measured_benefit(before_f1, before_clip, after_f1, after_clip)
        row["enhancement_benefits"] = benefits
        row["benefit_label_source"] = "measured_object_f1_and_clip_delta_equal_weight_v1" if benefits else None
        labelled += len(benefits)
        complete_rows += len(benefits) == len(ENHANCEMENTS)
    if args.include_only_complete_benefits:
        rows = [row for row in rows if len(row.get("enhancement_benefits") or {}) == len(ENHANCEMENTS)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "samples": len(rows), "measured_source_views": len(scores),
                      "measured_operator_labels": labelled, "complete_benefit_samples": complete_rows,
                      "retained_only_complete": bool(args.include_only_complete_benefits),
                      "benefit_formula": "0.5 * (object_F1_delta + CLIP_similarity_delta)"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
