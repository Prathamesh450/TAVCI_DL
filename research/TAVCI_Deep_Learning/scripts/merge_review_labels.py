"""Overlay adjudicated outcomes onto independent-review consensus labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            key = (row["source_image_id"].strip(), row["claim_id"].strip())
            if key in rows:
                raise ValueError(f"duplicate label for {key} in {path}")
            rows[key] = row
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--adjudications", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combined = load(args.consensus)
    original_n = len(combined)
    adjudicated = load(args.adjudications)
    combined.update(adjudicated)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_image_id", "claim_id", "label", "label_source"])
        writer.writeheader()
        for key, row in sorted(combined.items()):
            writer.writerow({"source_image_id": key[0], "claim_id": key[1], "label": row.get("label", "uncertain"),
                             "label_source": row.get("label_source", "human_consensus_unresolved")})
    print(json.dumps({"output": str(args.output), "consensus_rows": original_n,
                      "adjudication_rows": len(adjudicated), "final_rows": len(combined)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
