"""Train and compare Phase 31 prioritizers on compatible frozen, family-disjoint tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.features import FEATURE_NAMES

CAPTION_FEATURES = (
    "caption_object_mention_original", "caption_object_mention_fraction",
    "caption_object_mention_transformed_fraction", "caption_object_mention_transformed_std",
    "caption_object_mention_any_transformed", "caption_object_mention_all_transformed",
    "caption_presence_change_fraction", "caption_transformation_only_appearance",
    "caption_disappearance", "caption_cross_view_instability", "caption_transform_missing",
)
BASE_STABILITY = ("occurrence_fraction", "support_fraction", "appearance_count_norm",
                  "disappearance_count_norm", "trajectory_conflict")
STABILITY = BASE_STABILITY + ("caption_object_mention_fraction", "caption_object_mention_transformed_fraction",
             "caption_object_mention_transformed_std", "caption_object_mention_any_transformed",
             "caption_object_mention_all_transformed", "caption_presence_change_fraction",
             "caption_transformation_only_appearance", "caption_disappearance",
             "caption_cross_view_instability")
ORIGINAL_NAMES = tuple(name for name in FEATURE_NAMES if name not in BASE_STABILITY) + (
    "caption_object_mention_original", "caption_transform_missing")
CLIP = ("clip_support_strength", "clip_missing")
OWL = ("detector_confidence_max", "detector_confidence_mean", "detector_missing",
       "detector_no_subject_match")
CLAIM_TYPE_FEATURES = ("claim_object", "claim_attribute", "claim_count", "claim_relation",
                       "claim_text", "claim_action", "claim_other")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def matrix(rows: list[dict], names: tuple[str, ...] | list[str], zero: tuple[str, ...] = ()) -> np.ndarray:
    out = np.empty((len(rows), len(names)), dtype=np.float32)
    for i, row in enumerate(rows):
        features = row["features"]
        for j, name in enumerate(names):
            out[i, j] = 0.0 if name in zero else float(features[name])
    if not np.isfinite(out).all():
        raise ValueError("non-finite feature values")
    return out


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for i in range(bins):
        mask = ((p >= edges[i]) & (p < edges[i + 1])) if i < bins - 1 else ((p >= edges[i]) & (p <= edges[i + 1]))
        if mask.any():
            result += float(mask.mean() * abs(float(y[mask].mean()) - float(p[mask].mean())))
    return result


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel().tolist()
    order = np.argsort(-p, kind="stable")
    budget_results = {}
    for pct in (1, 5, 10, 20):
        k = max(1, math.ceil(len(y) * pct / 100.0))
        budget_results[f"{pct}%"] = {
            "claims_reviewed": int(k), "precision_at_k": float(y[order[:k]].mean()),
            "recall_at_k": float(y[order[:k]].sum() / max(1, int(y.sum()))),
        }
    return {
        "n": int(len(y)), "correct": int((y == 0).sum()), "incorrect": int((y == 1).sum()),
        "accuracy": float(accuracy_score(y, pred)), "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
        "average_precision": float(average_precision_score(y, p)) if y.any() else None,
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, p)), "ece_10_bins": ece(y, p), "threshold": float(threshold),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
        "recall_at_10_percent_budget": budget_results["10%"]["recall_at_k"],
        "recall_at_verification_budgets": budget_results,
    }


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], p)))
    scores = [(f1_score(y, p >= t, zero_division=0), -abs(float(t) - 0.5), float(t)) for t in candidates]
    return max(scores)[2]


class TorchRanker(torch.nn.Module):
    def __init__(self, width: int, hidden: tuple[int, ...], dropout: float, batch_norm: bool):
        super().__init__()
        layers: list[torch.nn.Module] = []
        last = width
        for units in hidden:
            layers.append(torch.nn.Linear(last, units))
            if batch_norm:
                layers.append(torch.nn.BatchNorm1d(units))
            layers.extend((torch.nn.ReLU(), torch.nn.Dropout(dropout)))
            last = units
        layers.append(torch.nn.Linear(last, 1))
        self.network = torch.nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def fit_torch(name: str, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
              out_dir: Path, *, hidden: tuple[int, ...], dropout: float, batch_norm: bool,
              device: torch.device, seed: int, feature_names: tuple[str, ...],
              base_train: np.ndarray | None = None, base_val: np.ndarray | None = None,
              dataset_name: str = "MM-Hallu/RePOPE", label_source: str = "repope_corrected_ground_truth",
              max_epochs: int = 180, patience: int = 18) -> tuple[Callable, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TorchRanker(x_train.shape[1], hidden, dropout, batch_norm).to(device)
    scaler = StandardScaler().fit(x_train)
    xs = scaler.transform(x_train).astype(np.float32)
    xv = scaler.transform(x_val).astype(np.float32)
    tx = torch.from_numpy(xs).to(device)
    ty = torch.from_numpy(y_train.astype(np.float32)).to(device)
    vx = torch.from_numpy(xv).to(device)
    vy = torch.from_numpy(y_val.astype(np.float32)).to(device)
    train_offset = torch.zeros(len(y_train), device=device)
    val_offset = torch.zeros(len(y_val), device=device)
    if base_train is not None or base_val is not None:
        if base_train is None or base_val is None or len(base_train) != len(y_train) or len(base_val) != len(y_val):
            raise ValueError("residual ranking requires train and validation heuristic offsets")
        to_logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / np.clip(1 - p, 1e-5, 1))
        train_offset = torch.from_numpy(to_logit(base_train).astype(np.float32)).to(device)
        val_offset = torch.from_numpy(to_logit(base_val).astype(np.float32)).to(device)
    pos_weight = float((len(y_train) - y_train.sum()) / max(1, y_train.sum()))
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    batch = 128
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = rng.permutation(len(ty))
        for start in range(0, len(order), batch):
            inds = torch.as_tensor(order[start:start + batch], device=device)
            if len(inds) < 2 and batch_norm:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(tx[inds]) + train_offset[inds], ty[inds])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(loss_fn(model(vx) + val_offset, vy).cpu())
        history.append({"epoch": epoch, "validation_loss": val_loss})
        if val_loss < best_loss - 1e-5:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= patience:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    def predict(x: np.ndarray, base_score: np.ndarray | None = None) -> np.ndarray:
        scaled = scaler.transform(x).astype(np.float32)
        with torch.inference_mode():
            logits = model(torch.from_numpy(scaled).to(device))
            if base_score is not None:
                prior = np.log(np.clip(base_score, 1e-5, 1 - 1e-5) / np.clip(1 - base_score, 1e-5, 1))
                logits = logits + torch.from_numpy(prior.astype(np.float32)).to(device)
            return sigmoid(logits.cpu().numpy().astype(np.float64))

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{name}.pt"
    torch.save({"schema": "tavci-phase31-ranker-v1", "model": best_state,
                "input_dim": x_train.shape[1], "hidden_dims": list(hidden), "dropout": dropout,
                "feature_names": list(feature_names), "feature_schema": "tavci-phase31-repope-evidence-v1",
                "dataset": dataset_name, "label_source": label_source,
                "residual_to_heuristic": base_train is not None,
                "batch_norm": batch_norm, "scaler_mean": scaler.mean_.tolist(),
                "scaler_scale": scaler.scale_.tolist(), "positive_class_weight": pos_weight,
                "best_epoch": best_epoch, "validation_loss": best_loss, "seed": seed}, ckpt)
    curve = out_dir / f"{name}_history.json"
    curve.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    return predict, {"checkpoint": str(ckpt), "parameter_count": int(sum(p.numel() for p in model.parameters())),
                     "checkpoint_bytes": ckpt.stat().st_size,
                     "best_epoch": best_epoch, "epochs_run": len(history), "validation_loss": best_loss,
                     "positive_class_weight": pos_weight, "training_device": str(device), "history": history}


def fit_logistic(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
                 seed: int) -> tuple[Callable, dict]:
    scaler = StandardScaler().fit(x_train)
    model = LogisticRegression(max_iter=2000, class_weight="balanced", C=0.5, random_state=seed)
    model.fit(scaler.transform(x_train), y_train)
    return lambda x: model.predict_proba(scaler.transform(x))[:, 1], {
        "parameter_count": int(model.coef_.size + model.intercept_.size), "C": 0.5,
        "validation_average_precision": float(average_precision_score(y_val, model.predict_proba(scaler.transform(x_val))[:, 1])),
    }


def fit_scalar_calibrator(scores: np.ndarray, labels: np.ndarray, seed: int) -> tuple[Callable, dict]:
    """Map an unbounded prioritization score to probabilities using calibration rows only."""
    scaler = StandardScaler().fit(np.asarray(scores, dtype=np.float64).reshape(-1, 1))
    model = LogisticRegression(max_iter=2000, C=1.0, random_state=seed)
    model.fit(scaler.transform(np.asarray(scores, dtype=np.float64).reshape(-1, 1)), labels)

    def predict(value: np.ndarray) -> np.ndarray:
        matrix_value = np.asarray(value, dtype=np.float64).reshape(-1, 1)
        return model.predict_proba(scaler.transform(matrix_value))[:, 1]

    return predict, {"kind": "one-dimensional Platt calibration", "fit_split": "calibration",
                     "parameter_count": int(model.coef_.size + model.intercept_.size)}


def temperature_scale(logits: np.ndarray, y: np.ndarray, raw_p: np.ndarray) -> tuple[float, np.ndarray]:
    from scipy.optimize import minimize_scalar
    logits = np.log(np.clip(raw_p, 1e-7, 1 - 1e-7) / np.clip(1 - raw_p, 1e-7, 1))
    def objective(log_t: float) -> float:
        p = sigmoid(logits / math.exp(log_t))
        return float(-np.mean(y * np.log(np.clip(p, 1e-9, 1.0)) +
                              (1 - y) * np.log(np.clip(1 - p, 1e-9, 1.0))))
    result = minimize_scalar(objective, bounds=(-3.0, 3.0), method="bounded")
    temp = float(math.exp(result.x))
    return temp, sigmoid(logits / temp)


def bootstrap_ci(y: np.ndarray, scores: dict[str, np.ndarray], groups: np.ndarray,
                 *, repetitions: int, seed: int) -> dict:
    unique = np.unique(groups)
    membership = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    values = {name: {"average_precision": [], "recall_at_5_percent_budget": [],
                     "recall_at_10_percent_budget": [], "recall_at_20_percent_budget": []} for name in scores}
    for _ in range(repetitions):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([membership[group] for group in sampled])
        yy = y[indices]
        if not yy.any() or yy.all():
            continue
        for name, score in scores.items():
            p = score[indices]
            values[name]["average_precision"].append(float(average_precision_score(yy, p)))
            order = np.argsort(-p, kind="stable")
            for pct in (5, 10, 20):
                k = max(1, math.ceil(len(yy) * pct / 100.0))
                values[name][f"recall_at_{pct}_percent_budget"].append(float(yy[order[:k]].sum() / yy.sum()))
    result = {}
    for name, outcomes in values.items():
        result[name] = {}
        for metric_name, vals in outcomes.items():
            result[name][metric_name] = {
                "lower_95": float(np.quantile(vals, 0.025)), "upper_95": float(np.quantile(vals, 0.975)),
                "valid_resamples": len(vals),
            }
    return result


def bootstrap_pair_ci(y: np.ndarray, first: np.ndarray, second: np.ndarray, groups: np.ndarray,
                      *, repetitions: int, seed: int) -> dict:
    """Paired image-family bootstrap for score differences on identical rows."""
    unique = np.unique(groups)
    membership = {group: np.flatnonzero(groups == group) for group in unique}
    rng = np.random.default_rng(seed)
    deltas = {"average_precision": [], "recall_at_5_percent_budget": [],
              "recall_at_10_percent_budget": [], "recall_at_20_percent_budget": []}

    def values(labels: np.ndarray, ranking: np.ndarray) -> dict[str, float]:
        order = np.argsort(-ranking, kind="stable")
        result = {"average_precision": float(average_precision_score(labels, ranking))}
        for pct in (5, 10, 20):
            count = max(1, math.ceil(len(labels) * pct / 100.0))
            result[f"recall_at_{pct}_percent_budget"] = float(labels[order[:count]].sum() / labels.sum())
        return result

    for _ in range(repetitions):
        sampled = rng.choice(unique, size=len(unique), replace=True)
        indices = np.concatenate([membership[group] for group in sampled])
        labels = y[indices]
        if not labels.any() or labels.all():
            continue
        a, b = values(labels, first[indices]), values(labels, second[indices])
        for key in deltas:
            deltas[key].append(a[key] - b[key])
    return {key: {"mean_delta": float(np.mean(values)),
                  "lower_95": float(np.quantile(values, 0.025)),
                  "upper_95": float(np.quantile(values, 0.975)),
                  "valid_resamples": len(values)} for key, values in deltas.items()}


def proxy_scores(rows: list[dict]) -> dict[str, np.ndarray]:
    out = {name: [] for name in ("tavci_hand_weighted_proxy", "random_prioritization",
                                 "transformation_instability_only", "clip_only", "detector_only",
                                 "combined_visual_evidence_heuristic")}
    for index, row in enumerate(rows):
        f = row["features"]
        instability = float(f.get("caption_cross_view_instability", 0.0))
        transformation_only = float(f.get("caption_transformation_only_appearance", 0.0))
        disappearance = float(f.get("caption_disappearance", 0.0))
        detector = (1.0 - float(f.get("detector_confidence_max", 0.0))) if not f.get("detector_missing", 0.0) else 0.0
        localizable = 1.0 - float(f.get("detector_no_subject_match", 0.0))
        clip = max(0.0, min(1.0, 1.0 - float(f.get("clip_support_strength", 0.0)))) if not f.get("clip_missing", 0.0) else 0.0
        # Phase 31 proxy implements existing selector weights on available benchmark inputs;
        # unsupported prior-verdict/importance fields are explicitly constant/unavailable.
        tavci = 5.0 * instability + 4.0 * transformation_only + 3.0 * disappearance + 2.0 + 1.0 + localizable
        out["tavci_hand_weighted_proxy"].append(tavci)
        random_key = f"phase31-random:{row.get('claim_id', index)}".encode("utf-8")
        random_value = int.from_bytes(hashlib.sha256(random_key).digest()[:8], "big") / 2**64
        out["random_prioritization"].append(random_value)
        out["transformation_instability_only"].append(instability)
        out["clip_only"].append(clip)
        out["detector_only"].append(detector)
        out["combined_visual_evidence_heuristic"].append((instability + clip + detector) / 3.0)
    return {name: np.asarray(value, dtype=np.float64) for name, value in out.items()}


def prediction_latency_ms(predictor: Callable, x: np.ndarray, base: np.ndarray | None = None,
                          repeats: int = 5) -> float:
    started = time.perf_counter()
    for _ in range(repeats):
        predictor(x, base) if base is not None else predictor(x)
    return 1000.0 * (time.perf_counter() - started) / (repeats * max(1, len(x)))


def random_baseline_summary(y: np.ndarray, *, repetitions: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    aps, aucs, recall10 = [], [], []
    for _ in range(repetitions):
        p = rng.random(len(y))
        aps.append(float(average_precision_score(y, p)))
        aucs.append(float(roc_auc_score(y, p)))
        k = max(1, math.ceil(0.10 * len(y)))
        selected = np.argsort(-p, kind="stable")[:k]
        recall10.append(float(y[selected].sum() / max(1, y.sum())))
    return {"repetitions": repetitions, "seed": seed,
            "average_precision_mean": float(np.mean(aps)), "average_precision_std": float(np.std(aps)),
            "roc_auc_mean": float(np.mean(aucs)), "roc_auc_std": float(np.std(aucs)),
            "recall_at_10_percent_budget_mean": float(np.mean(recall10)),
            "recall_at_10_percent_budget_std": float(np.std(recall10))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--bootstrap-repetitions", type=int, default=600)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dataset-name", default="MM-Hallu/RePOPE")
    parser.add_argument("--label-source", default="repope_corrected_ground_truth")
    args = parser.parse_args()
    all_rows = read_jsonl(args.manifest)
    excluded_rows = 0
    rows = all_rows
    if args.label_source == "mhal_benchmark_human_span_annotation":
        rows = [row for row in all_rows if row.get("benchmark_label") in {"ACCURATE", "INACCURATE"}]
        excluded_rows = len(all_rows) - len(rows)
    if not rows or not all(all(name in r["features"] for name in CAPTION_FEATURES) for r in rows):
        parser.error("complete caption features are required before training")
    if any(any(key in row["features"] for key in ("label", "ground_truth_label", "benchmark_answer")) for row in rows):
        parser.error("a target label or benchmark answer has entered the feature map")
    if any(row.get("label_source") != args.label_source for row in rows):
        parser.error("mixed or unexpected label provenance")
    if any(row.get("label") not in (0, 1) for row in rows):
        parser.error("usable rows must have binary labels 0 or 1")
    row_keys = [(str(row["source_image_id"]), str(row["claim_id"])) for row in rows]
    if len(set(row_keys)) != len(row_keys):
        parser.error("duplicate source image/claim rows are not allowed")
    groups = {s: [r for r in rows if r["split"] == s] for s in ("train", "validation", "calibration", "test")}
    seen: dict[str, set[str]] = {}
    for split, part in groups.items():
        seen[split] = {r["image_family"] for r in part}
    for left in seen:
        for right in seen:
            if left < right and seen[left] & seen[right]:
                parser.error(f"image family leakage between {left} and {right}")
    train, val, cal, test = (groups[name] for name in ("train", "validation", "calibration", "test"))
    names = tuple(FEATURE_NAMES) + CAPTION_FEATURES
    y_train = np.asarray([r["label"] for r in train], dtype=np.int64)
    y_val = np.asarray([r["label"] for r in val], dtype=np.int64)
    y_cal = np.asarray([r["label"] for r in cal], dtype=np.int64)
    y_test = np.asarray([r["label"] for r in test], dtype=np.int64)
    x_train, x_val, x_cal, x_test = (matrix(part, names) for part in (train, val, cal, test))
    x_test_original = matrix(test, ORIGINAL_NAMES)
    x_train_original = matrix(train, ORIGINAL_NAMES)
    x_val_original = matrix(val, ORIGINAL_NAMES)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but torch reports it unavailable")
    out = args.output_dir
    model_dir = out / "checkpoints"
    raw_scores: dict[str, np.ndarray] = proxy_scores(test)
    model_info: dict[str, dict] = {}
    rng = np.random.default_rng(args.seed)
    raw_scores["majority_class"] = np.full(len(test), float(y_train.mean()))

    start = time.perf_counter()
    logit_predict, info = fit_logistic(x_train_original, y_train, x_val_original, y_val, args.seed)
    raw_scores["logistic_regression_original_image"] = logit_predict(x_test_original)
    model_info["logistic_regression_original_image"] = {**info, "input_features": list(ORIGINAL_NAMES),
        "inference_milliseconds_per_claim": prediction_latency_ms(logit_predict, x_test_original)}
    full_log_predict, info = fit_logistic(x_train, y_train, x_val, y_val, args.seed)
    raw_scores["logistic_regression_full"] = full_log_predict(x_test)
    model_info["logistic_regression_full"] = {**info, "input_features": list(names),
        "inference_milliseconds_per_claim": prediction_latency_ms(full_log_predict, x_test)}
    model_info["logistic_fit_seconds"] = {"total": time.perf_counter() - start}

    torch_specs = {
        "shallow_neural_network": (x_train, x_val, x_test, (32,), 0.10, False),
        "crn_full": (x_train, x_val, x_test, (64, 32), 0.20, True),
        "crn_original_image_only": (x_train_original, x_val_original, x_test_original, (64, 32), 0.20, True),
        "residual_crn": (x_train, x_val, x_test, (64, 32), 0.20, True),
    }
    for key in ("no_transformation_stability", "no_clip", "no_owlv2", "no_claim_category"):
        if key == "no_transformation_stability":
            zero = STABILITY
        elif key == "no_clip":
            zero = CLIP
        elif key == "no_owlv2":
            zero = OWL
        else:
            zero = CLAIM_TYPE_FEATURES
        torch_specs[f"crn_{key}"] = (
            matrix(train, names, zero), matrix(val, names, zero), matrix(test, names, zero),
            (64, 32), 0.20, True)

    predictor_registry: dict[str, Callable] = {}
    for key, (xt, xv, xe, hidden, dropout, batch_norm) in torch_specs.items():
        started = time.perf_counter()
        residual = key == "residual_crn"
        base_train = proxy_scores(train)["combined_visual_evidence_heuristic"] if residual else None
        base_val = proxy_scores(val)["combined_visual_evidence_heuristic"] if residual else None
        base_test = proxy_scores(test)["combined_visual_evidence_heuristic"] if residual else None
        predictor, info = fit_torch(key, xt, y_train, xv, y_val, model_dir,
                                    hidden=hidden, dropout=dropout, batch_norm=batch_norm,
                                    device=device, seed=args.seed,
                                    feature_names=tuple(ORIGINAL_NAMES if key == "crn_original_image_only" else names),
                                    base_train=base_train, base_val=base_val,
                                    dataset_name=args.dataset_name, label_source=args.label_source)
        raw_scores[key] = predictor(xe, base_test) if residual else predictor(xe)
        predictor_registry[key] = predictor
        info["inference_milliseconds_per_claim"] = prediction_latency_ms(predictor, xe, base_test if residual else None)
        if residual:
            info["residual_base"] = "combined visual evidence heuristic; label-free frozen feature inputs"
        info["fit_seconds"] = time.perf_counter() - started
        info["input_features"] = list(ORIGINAL_NAMES if key == "crn_original_image_only" else names)
        model_info[key] = info

    # Threshold selection uses validation only. Temperature fitting uses the separate calibration split.
    calibrated_test: dict[str, np.ndarray] = {}
    thresholds: dict[str, float] = {}
    fixed_names = set(proxy_scores(test))
    proxy_val, proxy_cal = proxy_scores(val), proxy_scores(cal)
    for name in fixed_names:
        calibrator, calibration_info = fit_scalar_calibrator(proxy_cal[name], y_cal, args.seed)
        calibrated_val = calibrator(proxy_val[name])
        calibrated_test[name] = calibrator(raw_scores[name])
        thresholds[name] = best_f1_threshold(y_val, calibrated_val)
        model_info[name] = calibration_info
    calibrated_test["majority_class"] = raw_scores["majority_class"]
    thresholds["majority_class"] = 0.5
    for name, score_test in raw_scores.items():
        if name in fixed_names or name == "majority_class":
            continue
        if name == "logistic_regression_original_image":
            val_p, cal_p = logit_predict(x_val_original), logit_predict(matrix(cal, ORIGINAL_NAMES))
        elif name == "logistic_regression_full":
            val_p, cal_p = full_log_predict(x_val), full_log_predict(x_cal)
        else:
            pred = predictor_registry[name]
            zero_features = (STABILITY if name.endswith("no_transformation_stability") else
                             CLIP if name.endswith("no_clip") else
                             OWL if name.endswith("no_owlv2") else
                             CLAIM_TYPE_FEATURES if name.endswith("no_claim_category") else ())
            val_x = x_val_original if name == "crn_original_image_only" else matrix(val, names, zero_features)
            cal_x = matrix(cal, ORIGINAL_NAMES) if name == "crn_original_image_only" else matrix(cal, names, zero_features)
            if name == "residual_crn":
                val_base = proxy_scores(val)["combined_visual_evidence_heuristic"]
                cal_base = proxy_scores(cal)["combined_visual_evidence_heuristic"]
                val_p, cal_p = pred(val_x, val_base), pred(cal_x, cal_base)
            else:
                val_p, cal_p = pred(val_x), pred(cal_x)
        # Temperature calibration is fit on the held-out calibration group and evaluated on test.
        logits_cal = np.log(np.clip(cal_p, 1e-7, 1 - 1e-7) / np.clip(1 - cal_p, 1e-7, 1))
        temp, _ = temperature_scale(logits_cal, y_cal, cal_p)
        logits_val = np.log(np.clip(val_p, 1e-7, 1 - 1e-7) / np.clip(1 - val_p, 1e-7, 1))
        logits_test = np.log(np.clip(score_test, 1e-7, 1 - 1e-7) / np.clip(1 - score_test, 1e-7, 1))
        calibrated_val = sigmoid(logits_val / temp)
        calibrated_test[name] = sigmoid(logits_test / temp)
        thresholds[name] = best_f1_threshold(y_val, calibrated_val)
        model_info.setdefault(name, {})["temperature_calibration"] = {"temperature": temp, "fit_split": "calibration"}

    evaluation = {}
    for name, scores in calibrated_test.items():
        evaluation[name] = metrics(y_test, scores, thresholds[name])
        evaluation[name]["model"] = model_info.get(name, {"kind": "fixed heuristic"})
    # Random ranking is stochastic; retain one seeded realization for rank metrics and disclose it.
    groups_test = np.asarray([row["image_family"] for row in test])
    ci = bootstrap_ci(y_test, calibrated_test, groups_test, repetitions=args.bootstrap_repetitions, seed=args.seed)
    for name in evaluation:
        evaluation[name]["family_bootstrap_95pct_ci"] = ci[name]
    comparison_pairs = (
        ("crn_full", "logistic_regression_full"),
        ("crn_full", "logistic_regression_original_image"),
        ("crn_full", "crn_original_image_only"),
        ("crn_full", "crn_no_transformation_stability"),
        ("crn_full", "crn_no_claim_category"),
        ("crn_no_claim_category", "logistic_regression_full"),
        ("logistic_regression_full", "logistic_regression_original_image"),
        ("crn_full", "detector_only"),
    )
    paired = {}
    for first, second in comparison_pairs:
        if first in calibrated_test and second in calibrated_test:
            paired[f"{first}_minus_{second}"] = {
                "first": first, "second": second,
                "unit": "paired image-family bootstrap on identical test rows",
                "metrics": bootstrap_pair_ci(y_test, calibrated_test[first], calibrated_test[second], groups_test,
                                              repetitions=args.bootstrap_repetitions, seed=args.seed),
            }
    def categories_for(row: dict) -> list[str]:
        if row.get("benchmark_categories"):
            return list(row["benchmark_categories"])
        if args.label_source == "mhal_benchmark_human_span_annotation":
            return [kind for kind in ("object", "attribute", "count", "relation", "text", "action", "other")
                    if float(row["features"].get(f"claim_{kind}", 0.0)) >= 0.5]
        return []

    category_names = sorted({category_name for row in test for category_name in categories_for(row)})
    category = {}
    for cat in category_names:
        mask = np.asarray([cat in categories_for(row) for row in test])
        category[cat] = {name: metrics(y_test[mask], score[mask], thresholds[name]) for name, score in calibrated_test.items()}

    # Baseline and selected-model metadata.
    report = {
        "schema": "tavci-phase31-supervised-research-evaluation-v1", "seed": args.seed,
        "dataset": args.dataset_name, "label_source": args.label_source,
        "excluded_non_binary_rows": excluded_rows,
        "category_source": ("claim type inferred by the pre-label ClaimExtractor; categories are not dataset-provided"
                            if args.label_source == "mhal_benchmark_human_span_annotation"
                            else "benchmark-provided RePOPE population categories"),
        "frozen_manifest": str(args.manifest), "frozen_manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "frozen_test_manifest_used_once": True,
        "split_counts": {s: {"rows": len(part), "families": len(seen[s]),
                             "correct": int(sum(r["label"] == 0 for r in part)),
                             "incorrect": int(sum(r["label"] == 1 for r in part))} for s, part in groups.items()},
        "device": {"requested": args.device, "actual": str(device),
                   "cuda_available": torch.cuda.is_available(), "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
        "features": {"original_image": list(ORIGINAL_NAMES), "transformation_caption": [n for n in CAPTION_FEATURES if n not in {"caption_object_mention_original", "caption_transform_missing"}],
                     "category_feature_ablation": "claim type is encoded in the feature map; task-specific category caveats are recorded above"},
        "methods": evaluation, "per_category": category, "paired_comparisons": paired,
        "random_baseline_distribution": random_baseline_summary(y_test, repetitions=1000, seed=args.seed + 1),
        "bootstrap": {"unit": "image_family", "repetitions": args.bootstrap_repetitions, "seed": args.seed,
                      "metrics": ["average_precision", "recall_at_10_percent_budget"]},
        "limitations": ([
            "M-HalDetect labels response spans, not atomic facts; all results are reported as a span-level task.",
            "ANALYSIS and UNSURE spans are excluded from binary training and evaluation.",
            "M-HalDetect features contain original-image OWLv2 and CLIP evidence; transformed captions were unavailable and marked missing.",
            "Per-category groups use ClaimExtractor categories, not human-provided hallucination categories.",
            "The M-Hal subset uses source train-partition rows grouped into frozen family-disjoint splits because source validation images were unavailable locally.",
        ] if args.label_source == "mhal_benchmark_human_span_annotation" else [
            "RePOPE evaluates yes/no object existence, not caption-level atomic facts or other hallucination categories.",
            "The same RePOPE images/claims were explored in Phase 29 with a different split; Phase 31 is not project-level unseen data.",
            "The TAVCI hand-weighted score is a benchmark proxy: no original claim-verdict or claim-importance inputs exist for RePOPE questions.",
            "Caption mention is not proof of presence or absence; a claim still requires original-image verification.",
            "RePOPE benchmark population categories are not hallucination-type annotations.",
        ]),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    csv_columns = ("n", "incorrect", "accuracy", "precision", "recall", "f1", "average_precision", "roc_auc",
                   "brier", "ece_10_bins", "recall_at_10_percent_budget")
    (out / "comparison.csv").write_text("method," + ",".join(csv_columns) + "\n" +
        "".join(name + "," + ",".join(str(evaluation[name].get(k, "")) for k in csv_columns) + "\n"
               for name in evaluation), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(13, 6))
        ordered = sorted(evaluation, key=lambda k: evaluation[k]["average_precision"], reverse=True)
        ax.bar(range(len(ordered)), [evaluation[k]["average_precision"] for k in ordered], color="#447c9f")
        ax.set_xticks(range(len(ordered)), [k.replace("_", "\n") for k in ordered], fontsize=8)
        ax.set_ylabel("Average precision")
        ax.set_title(f"Phase 31 {args.dataset_name} test prioritization (n={len(test)}, errors={int(y_test.sum())})")
        ax.set_ylim(0, 1); ax.grid(axis="y", alpha=0.25); fig.tight_layout()
        fig.savefig(out / "baseline_comparison.png", dpi=180); plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 5))
        for key in ("shallow_neural_network", "crn_full", "crn_original_image_only",
                    "crn_no_transformation_stability", "crn_no_clip", "crn_no_owlv2",
                    "crn_no_claim_category"):
            history = model_info[key].get("history", [])
            if history:
                ax.plot([x["epoch"] for x in history], [x["validation_loss"] for x in history], label=key)
        ax.set_xlabel("Epoch"); ax.set_ylabel("Validation weighted BCE")
        ax.set_title("Validation loss and early stopping"); ax.grid(alpha=0.25); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=180); plt.close(fig)
        for key in ("logistic_regression_full", "crn_full", "detector_only"):
            cm = np.asarray(evaluation[key]["confusion_matrix_tn_fp_fn_tp"]).reshape(2, 2)
            fig, ax = plt.subplots(figsize=(5, 4))
            image = ax.imshow(cm, cmap="Blues")
            ax.set_xticks((0, 1), labels=("correct", "incorrect"))
            ax.set_yticks((0, 1), labels=("correct", "incorrect"))
            ax.set_xlabel("Predicted label")
            ax.set_ylabel("Reference label")
            ax.set_title(f"{key.replace('_', ' ')} confusion matrix")
            for row_index in range(2):
                for column_index in range(2):
                    ax.text(column_index, row_index, str(cm[row_index, column_index]),
                            ha="center", va="center", color="black")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout(); fig.savefig(out / f"{key}_confusion_matrix.png", dpi=180); plt.close(fig)
    except ImportError:
        report["chart_status"] = "matplotlib unavailable"
        (out / "comparison.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(out / "comparison.json"), "test_rows": len(test),
                      "test_errors": int(y_test.sum()), "best_by_ap": max(evaluation, key=lambda k: evaluation[k]["average_precision"]),
                      "average_precision": {k: v["average_precision"] for k, v in evaluation.items()},
                      "dataset": args.dataset_name,
                      "device": str(device)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
