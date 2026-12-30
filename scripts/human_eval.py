#!/usr/bin/env python
"""Blinded human evaluation of system outputs.

  python scripts/human_eval.py make-sheet --items results/vision_comparison/items_B.jsonl results/vision_comparison/items_D.jsonl \
        --out results/human_eval --seed 1
      -> sheet.csv (give this to raters; labels X1..Xn are shuffled per image)   key.json (KEEP PRIVATE)

  python scripts/human_eval.py analyse --ratings rater1.csv rater2.csv --key results/human_eval/key.json --out results/human_eval
      -> analysis.json : per-system means per dimension + Cohen's kappa / Krippendorff's alpha

Each rater fills faithfulness / hallucinations / completeness / usefulness (see DIMENSIONS) and writes their name in `rater`.
Items from SIMULATED runs are refused: raters must never be shown scripted output as if it were a model's.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.human_eval import DIMENSIONS, analyse, load_ratings, make_blinded_sheet, write_sheet  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-sheet")
    m.add_argument("--items", nargs="+", required=True, type=Path, help="items_<SYSTEM>.jsonl files from compare_vision_models.py")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("analyse")
    a.add_argument("--ratings", nargs="+", required=True, type=Path)
    a.add_argument("--key", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    if args.cmd == "make-sheet":
        outputs = {}
        for p in args.items:
            name = p.stem.replace("items_", "")
            rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
            if any(r.get("meta", {}).get("simulated") for r in rows):
                sys.exit(f"{p} contains SIMULATED output; refusing to build a rating sheet from it.")
            outputs[name] = {r["id"]: r["text"] for r in rows}
        rows, key = make_blinded_sheet(outputs, args.seed)
        args.out.mkdir(parents=True, exist_ok=True)
        write_sheet(rows, args.out / "sheet.csv")
        (args.out / "key.json").write_text(json.dumps(key, indent=1))
        (args.out / "README.txt").write_text("Rate each row on:\n" + "\n".join(f"- {k}: {v}" for k, v in DIMENSIONS.items()) +
                                              "\nWrite your name in the 'rater' column. Do not share key.json with raters.\n")
        print(f"wrote {len(rows)} rows to {args.out}/sheet.csv ; key in {args.out}/key.json (private)")
    else:
        res = analyse(load_ratings(args.ratings), json.loads(args.key.read_text()))
        (args.out / "analysis.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
