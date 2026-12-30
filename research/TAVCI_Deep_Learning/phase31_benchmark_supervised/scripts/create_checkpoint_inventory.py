"""Index saved Phase 31 neural checkpoints with SHA-256 and model metadata."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
PHASE = ROOT / "research/TAVCI_Deep_Learning/phase31_benchmark_supervised"
RESULTS = PHASE / "results"


def main() -> int:
    rows: list[dict] = []
    for directory in ("repope_model_comparison", "mhal_model_comparison"):
        report = json.loads((RESULTS / directory / "comparison.json").read_text(encoding="utf-8"))
        for name, method in report["methods"].items():
            model = method.get("model", {})
            checkpoint = model.get("checkpoint")
            if not checkpoint:
                continue
            path = ROOT / Path(checkpoint.replace("\\", "/"))
            payload = path.read_bytes()
            rows.append({
                "dataset": report["dataset"], "method": name,
                "checkpoint": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
                "parameter_count": model.get("parameter_count"),
                "input_features": len(model.get("input_features", [])),
                "best_epoch": model.get("best_epoch"), "training_device": model.get("training_device"),
                "inference_milliseconds_per_claim_or_span": model.get("inference_milliseconds_per_claim"),
            })
    output = RESULTS / "checkpoint_inventory.json"
    output.write_text(json.dumps({"schema": "tavci-phase31-checkpoint-inventory-v1",
                                  "saved_neural_checkpoint_count": len(rows),
                                  "linear_models_saved_as_files": False, "checkpoints": rows},
                                 indent=2, sort_keys=True) + "\n", encoding="utf-8")
    csv_path = RESULTS / "checkpoint_inventory.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"count": len(rows), "json": str(output), "csv": str(csv_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
