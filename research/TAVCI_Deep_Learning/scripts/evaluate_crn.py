from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import CRNDataset
from research.TAVCI_Deep_Learning.features import FEATURE_NAMES, FEATURE_SCHEMA
from research.TAVCI_Deep_Learning.metrics import binary_classification_metrics, ranking_metrics
from research.TAVCI_Deep_Learning.models import CRN
from research.TAVCI_Deep_Learning.training import load_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a CRN checkpoint on a held-out claim split.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--split", default="test", choices=("validation", "test"))
    parser.add_argument("--allow-ineligible", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    ckpt = load_checkpoint(args.checkpoint, expected_kind="claim_reliability_network", map_location=device,
                           require_research_eligible=not args.allow_ineligible)
    if ckpt.get("feature_schema") != FEATURE_SCHEMA or ckpt.get("feature_names") != list(FEATURE_NAMES):
        parser.error("checkpoint CRN feature schema is incompatible")
    model = CRN(ckpt["config"]); model.load_state_dict(ckpt["model_state_dict"]); model.to(device).eval()
    ds = CRNDataset(args.manifest, split=args.split)
    train_ds = CRNDataset(args.manifest, split="train")
    loader = DataLoader(ds, batch_size=64, shuffle=False)
    logits, labels, test_features = [], [], []
    inference_seconds = 0.0
    with torch.inference_mode():
        for batch in loader:
            started = time.perf_counter()
            batch_logits = model(batch["features"].to(device)).cpu().tolist()
            inference_seconds += time.perf_counter() - started
            logits.extend(batch_logits)
            labels.extend(batch["label"].numpy().astype(int).tolist())
            test_features.extend(batch["features"].numpy().tolist())
    temperature = ckpt.get("temperature")
    z = np.asarray(logits, dtype=np.float64) / float(temperature or 1.0)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
    metrics = binary_classification_metrics(labels, probabilities)
    metrics.update({"evaluation_split": args.split, "calibrated": temperature is not None,
                    "temperature": temperature, "checkpoint_research_eligible": bool(ckpt.get("research_eligible")),
                    "label_sources": ckpt.get("dataset_metadata", {}).get("label_sources", []),
                    "model_inference_ms_per_claim": 1000 * inference_seconds / max(1, len(ds))})

    comparison = {"crn": ranking_metrics(labels, probabilities)}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        train_x = np.asarray([train_ds[i]["features"].numpy() for i in range(len(train_ds))], dtype=np.float64)
        train_y = np.asarray([int(train_ds[i]["label"].item()) for i in range(len(train_ds))], dtype=np.int64)
        if len(np.unique(train_y)) == 2:
            logistic = make_pipeline(StandardScaler(), LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=17))
            logistic.fit(train_x, train_y)
            logistic_scores = logistic.predict_proba(np.asarray(test_features))[:, 1]
            comparison["logistic_regression"] = ranking_metrics(labels, logistic_scores)
        else:
            comparison["logistic_regression"] = {"status": "unavailable", "reason": "training split needs both labels"}
    except ImportError:
        comparison["logistic_regression"] = {"status": "unavailable", "reason": "install scikit-learn"}

    feature_rows = ds.rows
    legacy = [row.get("legacy_tavci_priority") for row in feature_rows]
    if all(value is not None and np.isfinite(float(value)) for value in legacy):
        comparison["existing_tavci_hand_weighted"] = ranking_metrics(labels, [float(x) for x in legacy])
    else:
        comparison["existing_tavci_hand_weighted"] = {
            "status": "unavailable", "reason": "legacy TAVCI priorities were not preserved in every exported feature row"}
    instability_scores = [float(row["features"].get("trajectory_conflict", 0.0))
                          + float(row["features"].get("disappearance_count_norm", 0.0))
                          + max(0.0, 1.0 - float(row["features"].get("occurrence_fraction", 0.0)))
                          for row in feature_rows]
    comparison["instability_only"] = ranking_metrics(labels, instability_scores)
    if int(np.sum(labels)) == 0:
        comparison["random_selection"] = {"status": "unavailable", "reason": "test split contains no incorrect claims"}
    else:
        random_rows = []
        rng = np.random.default_rng(17)
        for _ in range(1000):
            random_rows.append(ranking_metrics(labels, rng.random(len(labels)))
                               ["recall_at_inspection_budgets"])
        budget_keys = random_rows[0].keys()
        comparison["random_selection"] = {"repetitions": 1000,
            "recall_at_inspection_budgets": {
                key: {"mean": float(np.mean([row[key]["recall_at_k"] for row in random_rows])),
                      "std": float(np.std([row[key]["recall_at_k"] for row in random_rows]))}
                for key in budget_keys}}
    metrics["held_out_ranking_comparison"] = comparison
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        names, ap = [], []
        for name, row in comparison.items():
            if row.get("pr_auc_average_precision") is not None:
                names.append(name.replace("_", " "))
                ap.append(float(row["pr_auc_average_precision"]))
        if names:
            fig, ax = plt.subplots(figsize=(8, 4.5))
            ax.bar(names, ap, color="#3478a6")
            ax.set_ylim(0, 1); ax.set_ylabel("Average precision (PR-AUC)")
            ax.set_title(f"Held-out claim prioritization comparison ({args.split})")
            ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=0.25)
            fig.tight_layout(); chart_path = args.output.with_name(args.output.stem + "_comparison.png")
            chart_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(chart_path, dpi=160); plt.close(fig)
            metrics["comparison_chart"] = str(chart_path)
    except ImportError:
        metrics["comparison_chart"] = "unavailable: install matplotlib"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
