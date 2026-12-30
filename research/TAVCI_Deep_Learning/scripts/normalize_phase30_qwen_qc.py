"""Normalize Qwen's exact-label first line while preserving its raw response."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    pattern = re.compile(r"^\s*(?:(?:label|decision)\s*[:\-]\s*)?(correct|incorrect|uncertain|not_assessable|yes|no|true|false)\b", re.I)
    aliases = {"yes": "correct", "true": "correct", "no": "incorrect", "false": "incorrect"}
    for row in rows:
        raw = str(row.get("raw_model_response", ""))
        match = pattern.search(raw)
        label = match.group(1).casefold() if match else "uncertain"
        label = aliases.get(label, label)
        evidence_match = re.search(r"\bevidence\s*:\s*([^\r\n]*)", raw, re.I)
        evidence = evidence_match.group(1).strip() if evidence_match else ""
        if not evidence and label == "uncertain":
            evidence = "Qwen did not return a parseable label and evidence sentence."
        elif not evidence:
            evidence = "Qwen returned a label without a separate evidence sentence."
        row["label"] = label
        row["evidence_description"] = evidence
        row["normalization"] = "first-line exact label or yes/no alias; raw output preserved"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                           encoding="utf-8")
    print(json.dumps({"rows": len(rows), "labels": {
        label: sum(row["label"] == label for row in rows)
        for label in ("correct", "incorrect", "uncertain", "not_assessable")},
        "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
