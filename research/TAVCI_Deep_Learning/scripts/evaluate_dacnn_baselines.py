"""Compare DA-CNN with frozen image-statistics and transparent fixed-rule baselines."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import assert_group_split_disjoint, read_jsonl
from research.TAVCI_Deep_Learning.metrics import (multiclass_metrics, recommendation_utility,
                                                  regression_metrics, top1_recommendation_accuracy,
                                                  tune_recommendation_threshold)
from research.TAVCI_Deep_Learning.models import DEGRADATION_CLASSES, ENHANCEMENTS


def image_statistics(path: Path) -> list[float]:
    with Image.open(path) as opened:
        rgb = np.asarray(opened.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float32) - smooth.astype(np.float32)
    return [float(gray.mean()), float(gray.std()), float(np.percentile(gray, 95) - np.percentile(gray, 5)),
            float(cv2.Laplacian(gray, cv2.CV_32F).var()), float(residual.std()),
            float((rgb.max(axis=2).astype(np.float32) - rgb.min(axis=2).astype(np.float32)).mean()),
            float(np.mean(gray < 12)), float(np.mean(gray > 243))]


def fixed_rule(values: list[float]) -> int:
    mean, _std, p90, lap_var, residual_std, _sat, _dark_clip, _light_clip = values
    if mean < 90:
        return DEGRADATION_CLASSES.index("low_light")
    if p90 < 52:
        return DEGRADATION_CLASSES.index("low_contrast")
    if lap_var < 30:
        return DEGRADATION_CLASSES.index("blurred")
    if residual_std > 13:
        return DEGRADATION_CLASSES.index("noisy")
    return DEGRADATION_CLASSES.index("clean")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chart", type=Path, required=True)
    parser.add_argument("--image-root", type=Path,
                        help="Image root for a separated Phase 29 manifest; defaults beside the manifest.")
    args = parser.parse_args()
    rows = read_jsonl(args.manifest)
    assert_group_split_disjoint(rows)
    root = args.image_root.resolve() if args.image_root else args.manifest.resolve().parent
    train = [row for row in rows if row.get("split") == "train"]
    test = [row for row in rows if row.get("split") == "test"]
    if not train or not test:
        parser.error("manifest requires non-empty train and held-out test splits")
    x_train = np.asarray([image_statistics(root / row["image_path"]) for row in train], dtype=np.float64)
    x_test = np.asarray([image_statistics(root / row["image_path"]) for row in test], dtype=np.float64)
    y_train = np.asarray([DEGRADATION_CLASSES.index(row["degradation_type"]) for row in train], dtype=int)
    y_test = np.asarray([DEGRADATION_CLASSES.index(row["degradation_type"]) for row in test], dtype=int)
    fixed_pred = [fixed_rule(value.tolist()) for value in x_test]
    result = {"schema": "tavci-phase28-dacnn-baselines-v1", "train_samples": len(train), "test_samples": len(test),
              "test_source_families": len({row["image_family"] for row in test}),
              "fixed_rule_thresholds": {"low_light_mean_gray_below": 90, "low_contrast_p95_p5_below": 52,
                                         "blur_laplacian_variance_below": 30, "noise_residual_std_above": 13},
              "fixed_rule": multiclass_metrics(y_test, fixed_pred, len(DEGRADATION_CLASSES)),
              "image_statistics_features": ["gray mean", "gray standard deviation", "p95-p5 range",
                  "Laplacian variance", "Gaussian residual standard deviation", "mean RGB range",
                  "dark-pixel fraction", "bright-pixel fraction"]}

    train_benefit = [row for row in train if all((row.get("enhancement_benefits") or {}).get(name) is not None
                                                  for name in ENHANCEMENTS)]
    validation = [row for row in rows if row.get("split") == "validation"]
    validation_benefit = [row for row in validation if all((row.get("enhancement_benefits") or {}).get(name) is not None
                                                           for name in ENHANCEMENTS)]
    test_benefit = [row for row in test if all((row.get("enhancement_benefits") or {}).get(name) is not None
                                                for name in ENHANCEMENTS)]
    if train_benefit and test_benefit:
        train_targets = np.asarray([[row["enhancement_benefits"][name] for name in ENHANCEMENTS]
                                    for row in train_benefit], dtype=np.float64)
        test_targets = np.asarray([[row["enhancement_benefits"][name] for name in ENHANCEMENTS]
                                   for row in test_benefit], dtype=np.float64)
        mean_prediction = np.tile(train_targets.mean(axis=0), (len(test_targets), 1))
        no_enhancement = np.zeros_like(test_targets)
        mean_threshold = 0.0
        if validation_benefit:
            val_targets = np.asarray([[row["enhancement_benefits"][name] for name in ENHANCEMENTS]
                                      for row in validation_benefit], dtype=np.float64)
            mean_val = np.tile(train_targets.mean(axis=0), (len(val_targets), 1))
            mean_threshold = float(tune_recommendation_threshold(val_targets, mean_val)["selected_threshold"])
        result["measured_benefit_baselines"] = {
            "train_complete_samples": len(train_benefit), "test_complete_samples": len(test_benefit),
            "validation_complete_samples": len(validation_benefit),
            "constant_train_mean_per_operator": {
                "operator_order": list(ENHANCEMENTS),
                "train_mean_benefit": train_targets.mean(axis=0).tolist(),
                "scalar_mae": regression_metrics(test_targets.reshape(-1), mean_prediction.reshape(-1))["mae"],
                "recommendation": top1_recommendation_accuracy(test_targets, mean_prediction),
                "recommendation_utility_at_zero": recommendation_utility(test_targets, mean_prediction),
                "validation_tuned_threshold": mean_threshold,
                "recommendation_utility_at_validation_threshold": recommendation_utility(
                    test_targets, mean_prediction, threshold=mean_threshold)},
            "always_no_enhancement": {
                "scalar_mae": regression_metrics(test_targets.reshape(-1), no_enhancement.reshape(-1))["mae"],
                "recommendation": top1_recommendation_accuracy(test_targets, no_enhancement),
                "recommendation_utility": recommendation_utility(test_targets, no_enhancement)}}
        if validation_benefit:
            benefit_train_x = np.asarray([image_statistics(root / row["image_path"]) for row in train_benefit],
                                         dtype=np.float64)
            benefit_validation_x = np.asarray([image_statistics(root / row["image_path"])
                                               for row in validation_benefit], dtype=np.float64)
            benefit_test_x = np.asarray([image_statistics(root / row["image_path"]) for row in test_benefit],
                                        dtype=np.float64)
            validation_targets = np.asarray([[row["enhancement_benefits"][name] for name in ENHANCEMENTS]
                                             for row in validation_benefit], dtype=np.float64)
            feature_mean = benefit_train_x.mean(axis=0)
            feature_scale = benefit_train_x.std(axis=0)
            feature_scale[feature_scale < 1e-8] = 1.0
            train_design = np.column_stack((np.ones(len(benefit_train_x)),
                                            (benefit_train_x - feature_mean) / feature_scale))
            ridge_penalty = np.eye(train_design.shape[1], dtype=np.float64)
            ridge_penalty[0, 0] = 0.0
            ridge_alpha = 10.0
            coefficients = np.linalg.solve(train_design.T @ train_design + ridge_alpha * ridge_penalty,
                                           train_design.T @ train_targets)

            def predict_statistics(features: np.ndarray) -> np.ndarray:
                design = np.column_stack((np.ones(len(features)), (features - feature_mean) / feature_scale))
                return np.clip(design @ coefficients, -1.0, 1.0)

            validation_prediction = predict_statistics(benefit_validation_x)
            test_prediction = predict_statistics(benefit_test_x)
            statistics_threshold = float(tune_recommendation_threshold(
                validation_targets, validation_prediction)["selected_threshold"])
            result["measured_benefit_baselines"]["image_statistics_ridge"] = {
                "fit_scope": "train only; standardized features and multi-output ridge coefficients",
                "ridge_alpha": ridge_alpha,
                "scalar_mae": regression_metrics(test_targets.reshape(-1), test_prediction.reshape(-1))["mae"],
                "recommendation": top1_recommendation_accuracy(test_targets, test_prediction),
                "recommendation_utility_at_zero": recommendation_utility(test_targets, test_prediction),
                "validation_tuned_threshold": statistics_threshold,
                "recommendation_utility_at_validation_threshold": recommendation_utility(
                    test_targets, test_prediction, threshold=statistics_threshold)}
    try:
        from sklearn.linear_model import LogisticRegression, Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced", random_state=2801))
        classifier.fit(x_train, y_train)
        result["image_statistics_logistic_regression"] = multiclass_metrics(y_test, classifier.predict(x_test), len(DEGRADATION_CLASSES))
        severity_train = np.asarray([float(row["severity"]) for row in train])
        severity_test = np.asarray([float(row["severity"]) for row in test])
        severity = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        severity.fit(x_train, severity_train)
        result["image_statistics_severity_ridge"] = regression_metrics(severity_test, severity.predict(x_test).tolist())
    except ImportError as exc:
        result["image_statistics_logistic_regression"] = {"status": "unavailable", "reason": str(exc)}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        methods = [("Fixed rules", result["fixed_rule"]["accuracy"])]
        if isinstance(result.get("image_statistics_logistic_regression"), dict) and "accuracy" in result["image_statistics_logistic_regression"]:
            methods.append(("Image statistics + logistic", result["image_statistics_logistic_regression"]["accuracy"]))
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        bars = ax.bar([item[0] for item in methods], [item[1] for item in methods], color=["#7586a8", "#3e8e78"][:len(methods)])
        ax.set_ylim(0, 1); ax.set_ylabel("Test accuracy"); ax.set_title("DA-CNN degradation classification baselines")
        for bar, (_, value) in zip(bars, methods):
            ax.text(bar.get_x() + bar.get_width() / 2, value + .015, f"{value:.3f}", ha="center")
        fig.tight_layout(); args.chart.parent.mkdir(parents=True, exist_ok=True); fig.savefig(args.chart, dpi=160); plt.close(fig)
    except ImportError:
        result["chart_status"] = "matplotlib unavailable"
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
