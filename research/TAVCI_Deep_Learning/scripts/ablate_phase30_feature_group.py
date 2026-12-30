"""Zero transformation-stability features while preserving grouped Phase 30 splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


STABILITY_FEATURES = ("occurrence_fraction", "support_fraction", "appearance_count_norm",
                      "disappearance_count_norm", "trajectory_conflict")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    output = []
    for row in rows:
        features = dict(row["features"])
        for name in STABILITY_FEATURES:
            features[name] = 0.0
        output.append({**row, "features": features,
                       "feature_ablation": "transformation_stability_zeroed",
                       "ablation_feature_names": list(STABILITY_FEATURES)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output),
                           encoding="utf-8")
    report = {"schema": "tavci-phase30-feature-ablation-v1", "source_manifest": str(args.input),
              "rows": len(output), "zeroed_features": list(STABILITY_FEATURES),
              "method": "zero selected features in train, validation, calibration and test before training",
              "same_architecture_and_split": True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
