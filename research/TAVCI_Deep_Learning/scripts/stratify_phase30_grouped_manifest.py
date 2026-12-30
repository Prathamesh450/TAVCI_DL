"""Create a deterministic image-family split with positive labels in each evaluation partition."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path


SPLITS = ("train", "validation", "calibration", "test")
RATIOS = (0.60, 0.15, 0.10, 0.15)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3008)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("image_family") or row["source_image_id"])].append(row)
    families = list(groups)
    exact = [len(families) * ratio for ratio in RATIOS]
    targets = [math.floor(value) for value in exact]
    for index in sorted(range(len(exact)), key=lambda i: exact[i] - targets[i], reverse=True)[:len(families)-sum(targets)]:
        targets[index] += 1
    positive_families = [family for family, items in groups.items() if any(int(row["label"]) == 1 for row in items)]
    negative_families = [family for family in families if family not in set(positive_families)]
    rng = random.Random(args.seed)
    rng.shuffle(positive_families)
    rng.shuffle(negative_families)
    family_split = {}
    # Reserve one positive family for every split when available, then assign extras to train.
    for index, family in enumerate(positive_families):
        family_split[family] = SPLITS[index] if index < len(SPLITS) else "train"
    current = {split: sum(value == split for value in family_split.values()) for split in SPLITS}
    for family in negative_families:
        eligible = [split for split in SPLITS if current[split] < targets[SPLITS.index(split)]]
        if not eligible:
            eligible = list(SPLITS)
        chosen = max(eligible, key=lambda split: targets[SPLITS.index(split)] - current[split])
        family_split[family] = chosen
        current[chosen] += 1
    output_rows = []
    for family, items in groups.items():
        for row in items:
            output_rows.append({**row, "split": family_split[family]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows),
                           encoding="utf-8")
    counts = {split: {"families": sum(value == split for value in family_split.values()),
                      "rows": sum(row["split"] == split for row in output_rows),
                      "correct": sum(row["split"] == split and int(row["label"]) == 0 for row in output_rows),
                      "incorrect": sum(row["split"] == split and int(row["label"]) == 1 for row in output_rows)}
              for split in SPLITS}
    report = {"schema": "tavci-phase30-group-stratified-split-v1", "seed": args.seed,
              "group_key": "image_family", "groups": len(families), "rows": len(rows),
              "positive_families": len(positive_families), "target_family_counts": dict(zip(SPLITS, targets)),
              "actual_split_counts": counts, "group_disjoint": len(family_split) == len(families),
              "warning": "split is grouped and weak-label stratified; per-split positive counts remain too small for stable claims"}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
