#!/usr/bin/env python
"""Validate a returned Kaggle result against the original job before importing its JSON."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloud_jobs import CloudJobError, validate_result_archive


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path, help="Original TAVCI cloud job ZIP")
    parser.add_argument("--result", required=True, type=Path, help="Downloaded Kaggle result ZIP")
    parser.add_argument("--output", type=Path, default=Path("results/cloud_import"))
    args = parser.parse_args(argv)
    try:
        result = validate_result_archive(args.job, args.result)
    except (OSError, CloudJobError) as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / f"{result['job_id']}.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Imported validated result for job {result['job_id']}: {result['status']} -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
