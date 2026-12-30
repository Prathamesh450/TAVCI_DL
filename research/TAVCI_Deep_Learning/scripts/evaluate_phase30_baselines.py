"""Compare CRN and evidence-only claim-prioritization baselines on the weak-label test split."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl, assert_group_split_disjoint
from research.TAVCI_Deep_Learning.features import FEATURE_NAMES
from research.TAVCI_Deep_Learning.metrics import ranking_metrics
from research.TAVCI_Deep_Learning.models import CRN
from research.TAVCI_Deep_Learning.training import load_checkpoint


def feature_array(row: dict) -> np.ndarray:
    return np.asarray([float(row["features"][name]) for name in FEATURE_NAMES], dtype=np.float32)


def crn_scores(path: Path, features: np.ndarray) -> tuple[np.ndarray, dict]:
    checkpoint = load_checkpoint(path, expected_kind="claim_reliability_network", map_location="cpu",
                                 require_research_eligible=False)
    model = CRN(checkpoint["config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.inference_mode():
        logits = model(torch.from_numpy(features)).numpy().astype(np.float64)
    temperature = float(checkpoint.get("temperature") or 1.0)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -40, 40)))
    return probabilities, checkpoint


def random_summary(labels: np.ndarray, *, seed: int = 3010, repetitions: int = 1000) -> dict:
    rng = np.random.default_rng(seed)
    trials = [ranking_metrics(labels, rng.random(len(labels))) for _ in range(repetitions)]
    output = {"repetitions": repetitions, "seed": seed}
    for key in ("pr_auc_average_precision", "roc_auc"):
        values = [float(item[key]) for item in trials if item[key] is not None]
        output[key] = {"mean": float(np.mean(values)) if values else None,
                       "std": float(np.std(values)) if values else None}
    output["recall_at_inspection_budgets"] = {}
    for budget in trials[0]["recall_at_inspection_budgets"]:
        values = [item["recall_at_inspection_budgets"][budget]["recall_at_k"] for item in trials]
        values = [float(value) for value in values if value is not None]
        output["recall_at_inspection_budgets"][budget] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None}
    return output


def score_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    result = ranking_metrics(labels, scores)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--crn-checkpoint", type=Path, required=True)
    parser.add_argument("--no-stability-checkpoint", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-chart", type=Path, required=True)
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    assert_group_split_disjoint(rows)
    train_rows = [row for row in rows if row.get("split") == "train"]
    test_rows = [row for row in rows if row.get("split") == "test"]
    if not train_rows or not test_rows:
        parser.error("manifest needs both train and test rows")
    y_train = np.asarray([int(row["label"]) for row in train_rows], dtype=np.int64)
    y_test = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int64)
    x_train = np.stack([feature_array(row) for row in train_rows])
    x_test = np.stack([feature_array(row) for row in test_rows])
    if len(np.unique(y_train)) < 2:
        parser.error("logistic regression requires both AI weak-label classes in train")

    scores: dict[str, np.ndarray] = {}
    crn, checkpoint = crn_scores(args.crn_checkpoint, x_test)
    ablated, ablated_checkpoint = crn_scores(args.no_stability_checkpoint, x_test)
    scores["crn_combined_learned"] = crn
    scores["crn_without_transformation_stability"] = ablated
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=3008))
    logistic.fit(x_train, y_train)
    scores["logistic_regression"] = logistic.predict_proba(x_test)[:, 1]

    scores["original_tavci_heuristic"] = np.asarray([float(row.get("legacy_tavci_priority", 0.0) or 0.0)
                                                     for row in test_rows])
    instability = []
    detector = []
    clip = []
    for row in test_rows:
        f = row["features"]
        instability.append(min(1.0, float(f.get("trajectory_conflict", 0.0)) +
                               float(f.get("disappearance_count_norm", 0.0)) +
                               max(0.0, 1.0 - float(f.get("occurrence_fraction", 0.0)))))
        if float(f.get("detector_missing", 0.0)) > 0.5:
            detector.append(0.0)
        else:
            detector.append(max(float(f.get("detector_no_subject_match", 0.0)),
                                1.0 - float(f.get("detector_confidence_max", 0.0))))
        clip.append(0.0 if float(f.get("clip_missing", 0.0)) > 0.5 else
                    max(0.0, min(1.0, 1.0 - float(f.get("clip_support_strength", 0.0)))))
    scores["instability_only"] = np.asarray(instability)
    scores["owlv2_only"] = np.asarray(detector)
    scores["clip_only"] = np.asarray(clip)
    scores["combined_evidence_mean"] = (scores["instability_only"] + scores["owlv2_only"] + scores["clip_only"]) / 3.0

    comparison = {name: score_metrics(y_test, value) for name, value in scores.items()}
    comparison["random_selection"] = random_summary(y_test)
    labels_count = {"correct": int(np.sum(y_test == 0)), "incorrect": int(np.sum(y_test == 1))}
    report = {
        "schema": "tavci-phase30-baseline-comparison-v1",
        "evaluation_split": "image-family-grouped weak-label test",
        "test_rows": len(test_rows), "test_label_counts": labels_count,
        "train_rows": len(train_rows), "train_label_counts": {"correct": int(np.sum(y_train == 0)),
                                                                  "incorrect": int(np.sum(y_train == 1))},
        "label_source": "ai_visual_annotator_phase30",
        "checkpoint_research_eligible": bool(checkpoint.get("research_eligible")),
        "no_stability_checkpoint_research_eligible": bool(ablated_checkpoint.get("research_eligible")),
        "baselines": comparison,
        "baseline_definitions": {
            "original_tavci_heuristic": "actual src.tavci.rank_targeted_claims replay; cached captions and OWLv2 detections; missing original verdict state documented separately",
            "instability_only": "trajectory_conflict + disappearance_count_norm + (1 - occurrence_fraction), clipped to [0,1]",
            "owlv2_only": "max(detector_no_subject_match, 1 - detector_confidence_max); zero when detector unavailable",
            "clip_only": "1 - clip_support_strength; zero when CLIP unavailable",
            "combined_evidence_mean": "mean of instability-only, OWLv2-only, and CLIP-only scores",
            "random_selection": "1000 seeded random rankings",
            "logistic_regression": "StandardScaler + balanced logistic regression fit on train split only",
            "crn_without_transformation_stability": "same CRN architecture and family split, with five trajectory stability inputs zeroed in every partition",
        },
        "limitations": ["AI labels are weak supervision, not independent ground truth.",
                        "Only one incorrect claim is in the held-out test split; all ranking metrics are unstable.",
                        "The training split contains one incorrect claim; model comparisons are exploratory only."],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    columns = ["baseline", "n", "incorrect_claims", "pr_auc_average_precision", "roc_auc",
               "recall_at_5pct", "recall_at_10pct", "recall_at_20pct"]
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for name, result in comparison.items():
            if name == "random_selection":
                writer.writerow({"baseline": name, "n": len(y_test), "incorrect_claims": int(y_test.sum()),
                                 "pr_auc_average_precision": result["pr_auc_average_precision"]["mean"],
                                 "roc_auc": result["roc_auc"]["mean"],
                                 "recall_at_5pct": result["recall_at_inspection_budgets"]["5%"]["mean"],
                                 "recall_at_10pct": result["recall_at_inspection_budgets"]["10%"]["mean"],
                                 "recall_at_20pct": result["recall_at_inspection_budgets"]["20%"]["mean"]})
            else:
                writer.writerow({"baseline": name, "n": result["n"], "incorrect_claims": result["incorrect_claims"],
                                 "pr_auc_average_precision": result["pr_auc_average_precision"],
                                 "roc_auc": result["roc_auc"],
                                 "recall_at_5pct": result["recall_at_inspection_budgets"]["5%"]["recall_at_k"],
                                 "recall_at_10pct": result["recall_at_inspection_budgets"]["10%"]["recall_at_k"],
                                 "recall_at_20pct": result["recall_at_inspection_budgets"]["20%"]["recall_at_k"]})
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        names = list(comparison)
        values = [comparison[name]["pr_auc_average_precision"]["mean"] if name == "random_selection"
                  else comparison[name]["pr_auc_average_precision"] for name in names]
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar([name.replace("_", "\n") for name in names], values, color="#4b87aa")
        ax.set_ylim(0, 1); ax.set_ylabel("Average precision (PR-AUC)")
        ax.set_title(f"Phase 30 claim prioritization on AI weak labels (n={len(y_test)}, incorrect={int(y_test.sum())})")
        ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        args.output_chart.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output_chart, dpi=170); plt.close(fig)
    except ImportError:
        report["chart_status"] = "matplotlib unavailable"
    print(json.dumps({"report": str(args.output_json), "table": str(args.output_csv),
                      "chart": str(args.output_chart), "test_rows": len(test_rows),
                      "test_label_counts": labels_count,
                      "ap": {name: result["pr_auc_average_precision"] for name, result in comparison.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
