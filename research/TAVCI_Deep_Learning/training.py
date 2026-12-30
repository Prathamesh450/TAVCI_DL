"""Reusable CPU/CUDA training loops, strict checkpoint I/O, and calibration."""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .features import FEATURE_SCHEMA
from .metrics import (binary_classification_metrics, multiclass_metrics, recommendation_utility,
                      regression_metrics, top1_recommendation_accuracy, tune_recommendation_threshold)
from .models import CRN, DACNN, CRNConfig, DACNNConfig, DEGRADATION_CLASSES


CHECKPOINT_SCHEMA = "tavci-deep-learning-checkpoint-v1"


@dataclass
class TrainConfig:
    epochs: int = 40
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    optimizer: str = "adamw"
    scheduler: str = "reduce_on_plateau"
    early_stopping_patience: int = 8
    seed: int = 17
    gradient_clip_norm: float = 5.0
    workers: int = 0
    use_class_weights: bool = True

    def validate(self) -> None:
        if self.epochs < 1 or self.batch_size < 2 or self.learning_rate <= 0 or self.early_stopping_patience < 1:
            raise ValueError("invalid training configuration")
        if self.optimizer not in {"adam", "adamw"}:
            raise ValueError("optimizer must be adam or adamw")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(device)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but PyTorch reports no available CUDA device")
    return result


def _optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.Optimizer:
    cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
    return cls(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def _loader(dataset: Any, cfg: TrainConfig, *, shuffle: bool) -> DataLoader:
    remainder = len(dataset) % cfg.batch_size
    # BatchNorm1d cannot train on a singleton last batch. Keep all examples in
    # validation; drop that one training singleton only when the rest form batches.
    drop_last = bool(shuffle and len(dataset) >= cfg.batch_size and remainder == 1)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.workers,
                      pin_memory=torch.cuda.is_available(), drop_last=drop_last)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _save_checkpoint(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def load_checkpoint(path: str | Path, *, expected_kind: str, map_location: str | torch.device = "cpu",
                    require_research_eligible: bool = False) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(payload, dict) or payload.get("checkpoint_schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported or unsafe checkpoint schema")
    if payload.get("model_kind") != expected_kind:
        raise ValueError(f"checkpoint kind {payload.get('model_kind')!r} does not match {expected_kind!r}")
    if require_research_eligible and not payload.get("research_eligible"):
        reasons = payload.get("eligibility_reasons") or ["checkpoint is not research eligible"]
        raise ValueError("checkpoint refused: " + "; ".join(str(x) for x in reasons))
    return payload


def _eligibility(dataset_metadata: Mapping[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if dataset_metadata.get("dataset_kind") != "rights_cleared_public_images":
        reasons.append("training images are not attested as rights-cleared public images")
    if dataset_metadata.get("synthetic_smoke"):
        reasons.append("synthetic smoke data cannot support research claims")
    if not dataset_metadata.get("source_image_grouped_split"):
        reasons.append("source-image grouped train/validation/test split is not attested")
    if dataset_metadata.get("model_prediction_labels_only"):
        reasons.append("labels are model-only proxy outputs without independent validation")
    if dataset_metadata.get("synthetic_labels"):
        reasons.append("synthetic labels are suitable for smoke checks, not research evaluation")
    if dataset_metadata.get("requires_measured_benefit_labels") and not dataset_metadata.get("measured_benefit_labels_complete"):
        reasons.append("enhancement-benefit head lacks complete measured benefit labels")
    if dataset_metadata.get("requires_human_claim_labels") and not dataset_metadata.get("claim_label_sources_approved"):
        reasons.append("claim labels are not independently reviewed human or auditable ground-truth labels")
    if dataset_metadata.get("source_family_grouped_split") is False:
        reasons.append("train/validation/test splits are not disjoint by source image and image family")
    return not reasons, reasons


def _history_plot(history: list[dict[str, float]], path: Path, title: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [int(row["epoch"]) for row in history]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(epochs, [row["train_loss"] for row in history], label="train")
    ax.plot(epochs, [row["validation_loss"] for row in history], label="validation")
    ax.set(xlabel="Epoch", ylabel="Loss", title=title)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _dacnn_loss(outputs: Mapping[str, torch.Tensor], batch: Mapping[str, torch.Tensor],
                *, severity_weight: float, benefit_weight: float,
                class_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, float]]:
    cls_loss = nn.functional.cross_entropy(outputs["degradation_logits"], batch["degradation_label"],
                                           weight=class_weights)
    sev_loss = nn.functional.smooth_l1_loss(outputs["severity"], batch["severity"])
    mask = batch["benefit_mask"].bool()
    if mask.any():
        ben_loss = nn.functional.smooth_l1_loss(outputs["enhancement_benefit"][mask], batch["benefits"][mask])
    else:
        ben_loss = outputs["enhancement_benefit"].sum() * 0.0
    total = cls_loss + severity_weight * sev_loss + benefit_weight * ben_loss
    return total, {"classification_loss": float(cls_loss.detach()),
                   "severity_loss": float(sev_loss.detach()), "benefit_loss": float(ben_loss.detach()),
                   "benefit_labels": int(mask.sum().item())}


def _epoch_dacnn(model: DACNN, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
                 device: torch.device, cfg: TrainConfig, severity_weight: float,
                 benefit_weight: float, class_weights: torch.Tensor | None = None) -> tuple[float, dict[str, list[Any]]]:
    training = optimizer is not None
    model.train(training)
    total = 0.0
    n = 0
    collected: dict[str, list[Any]] = {k: [] for k in ("class_y", "class_p", "severity_y", "severity_p",
                                                        "benefit_y", "benefit_p", "benefit_scalar_y", "benefit_scalar_p")}
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        target = {k: batch[k].to(device, non_blocking=True) for k in
                  ("degradation_label", "severity", "benefits", "benefit_mask")}
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            outputs = model(x)
            loss, _ = _dacnn_loss(outputs, target, severity_weight=severity_weight,
                                  benefit_weight=benefit_weight, class_weights=class_weights)
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite DA-CNN loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
                optimizer.step()
        total += float(loss.detach()) * len(x)
        n += len(x)
        collected["class_y"].extend(target["degradation_label"].cpu().tolist())
        collected["class_p"].extend(outputs["degradation_logits"].argmax(dim=1).detach().cpu().tolist())
        collected["severity_y"].extend(target["severity"].cpu().tolist())
        collected["severity_p"].extend(outputs["severity"].detach().cpu().tolist())
        mask = target["benefit_mask"].cpu().numpy().astype(bool)
        target_benefits = target["benefits"].cpu().numpy()
        predicted_benefits = outputs["enhancement_benefit"].detach().cpu().numpy()
        if mask.any():
            collected["benefit_scalar_y"].extend(target_benefits[mask].tolist())
            collected["benefit_scalar_p"].extend(predicted_benefits[mask].tolist())
            complete_rows = mask.all(axis=1)
            if complete_rows.any():
                collected["benefit_y"].extend(target_benefits[complete_rows].tolist())
                collected["benefit_p"].extend(predicted_benefits[complete_rows].tolist())
    return total / max(n, 1), collected


def train_dacnn(model: DACNN, train_dataset: Any, validation_dataset: Any, output_dir: str | Path,
                *, config: TrainConfig | None = None, device: str = "auto",
                dataset_metadata: Mapping[str, Any] | None = None, resume_from: str | Path | None = None,
                severity_weight: float = 1.0, benefit_weight: float = 1.0,
                class_balance: str = "none") -> dict[str, Any]:
    if class_balance not in {"none", "inverse", "inverse_sqrt"}:
        raise ValueError("class_balance must be none, inverse, or inverse_sqrt")
    cfg = config or TrainConfig()
    cfg.validate(); seed_everything(cfg.seed)
    device_obj = choose_device(device)
    model.to(device_obj)
    class_weights = None
    if class_balance != "none":
        class_index = {name: index for index, name in enumerate(DEGRADATION_CLASSES)}
        labels = np.asarray([class_index[str(row["degradation_type"])] for row in getattr(train_dataset, "rows", [])],
                            dtype=np.int64)
        counts = np.bincount(labels, minlength=len(DEGRADATION_CLASSES)).astype(np.float64)
        if np.any(counts == 0):
            raise ValueError("class balancing requires at least one training sample from each degradation class")
        raw = counts.sum() / (len(counts) * counts)
        if class_balance == "inverse_sqrt":
            raw = np.sqrt(raw)
        raw /= raw.mean()
        class_weights = torch.tensor(raw, dtype=torch.float32, device=device_obj)
    optimizer = _optimizer(model, cfg)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
                 if cfg.scheduler == "reduce_on_plateau" else None)
    start_epoch = 1
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    if resume_from:
        old = load_checkpoint(resume_from, expected_kind="da_cnn", map_location=device_obj)
        model.load_state_dict(old["model_state_dict"])
        if old.get("optimizer_state_dict"):
            optimizer.load_state_dict(old["optimizer_state_dict"])
        if scheduler is not None and old.get("scheduler_state_dict"):
            scheduler.load_state_dict(old["scheduler_state_dict"])
        start_epoch = int(old.get("epoch", 0)) + 1
        source_best = Path(resume_from).resolve().parent / "best.pt"
        if not (out / "best.pt").exists() and source_best.is_file():
            _save_checkpoint(out / "best.pt", load_checkpoint(source_best, expected_kind="da_cnn"))
    train_loader, val_loader = _loader(train_dataset, cfg, shuffle=True), _loader(validation_dataset, cfg, shuffle=False)
    history_path = out / "history.json"
    history: list[dict[str, float]] = json.loads(history_path.read_text(encoding="utf-8")) if resume_from and history_path.is_file() else []
    prior_best = load_checkpoint(out / "best.pt", expected_kind="da_cnn") if (out / "best.pt").is_file() else {}
    best_loss = float(prior_best.get("validation_loss", float("inf")))
    best_epoch, stale = int(prior_best.get("epoch", 0)), 0
    started = time.time()
    metadata = dict(dataset_metadata or {})
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_loss, _ = _epoch_dacnn(model, train_loader, optimizer, device_obj, cfg, severity_weight,
                                     benefit_weight, class_weights)
        val_loss, val = _epoch_dacnn(model, val_loader, None, device_obj, cfg, severity_weight,
                                     benefit_weight, class_weights)
        if scheduler is not None:
            scheduler.step(val_loss)
        row = {"epoch": float(epoch), "train_loss": train_loss, "validation_loss": val_loss,
               "learning_rate": float(optimizer.param_groups[0]["lr"])}
        history.append(row)
        _write_json(out / "history.json", history)
        improved = val_loss < best_loss
        if improved:
            best_loss, best_epoch, stale = val_loss, epoch, 0
        else:
            stale += 1
        eligible, reasons = _eligibility(metadata)
        benefit_label_count = sum(
            sum(value is not None for value in (row.get("enhancement_benefits") or {}).values())
            for row in getattr(train_dataset, "rows", []))
        payload = {"checkpoint_schema": CHECKPOINT_SCHEMA, "model_kind": "da_cnn",
                   "config": model.config.to_dict(), "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                   "epoch": epoch,
                   "feature_schema": None, "dataset_metadata": metadata,
                   "research_eligible": eligible, "eligibility_reasons": reasons,
                   "training_config": asdict(cfg), "validation_loss": val_loss,
                   "class_balance": class_balance,
                   "class_weights": class_weights.detach().cpu().tolist() if class_weights is not None else None,
                   "best_validation_loss": best_loss, "epochs_since_best": stale,
                   "best_validation_metrics": _dacnn_metrics(val, tune_threshold=True),
                   "benefit_label_count_train": benefit_label_count}
        _save_checkpoint(out / "last.pt", payload)
        if improved:
            _save_checkpoint(out / "best.pt", payload)
        if stale >= cfg.early_stopping_patience:
            break
    best_payload = load_checkpoint(out / "best.pt", expected_kind="da_cnn", map_location=device_obj)
    model.load_state_dict(best_payload["model_state_dict"])
    final_loss, val = _epoch_dacnn(model, val_loader, None, device_obj, cfg, severity_weight,
                                   benefit_weight, class_weights)
    metrics = _dacnn_metrics(val, tune_threshold=True)
    metrics.update({"best_epoch": best_epoch, "best_validation_loss": best_loss,
                    "epochs_completed": len(history), "device": str(device_obj),
                    "elapsed_seconds": round(time.time() - started, 3),
                    "research_eligible": _eligibility(metadata)[0],
                    "eligibility_reasons": _eligibility(metadata)[1]})
    _write_json(out / "validation_metrics.json", metrics)
    _history_plot(history, out / "training_curves.png", "DA-CNN training")
    return {"history": history, "metrics": metrics, "checkpoint": str(out / "best.pt")}


def _dacnn_metrics(rows: Mapping[str, list[Any]], *, tune_threshold: bool = False) -> dict[str, Any]:
    metrics = {"degradation_classification": multiclass_metrics(rows["class_y"], rows["class_p"], len(DEGRADATION_CLASSES)),
               "severity": regression_metrics(rows["severity_y"], rows["severity_p"])}
    if rows["benefit_scalar_y"]:
        scalar_metrics = regression_metrics(rows["benefit_scalar_y"], rows["benefit_scalar_p"])
        if rows["benefit_y"]:
            target = np.asarray(rows["benefit_y"], dtype=np.float64)
            prediction = np.asarray(rows["benefit_p"], dtype=np.float64)
            recommendation = top1_recommendation_accuracy(target, prediction)
            recommendation["single_operator_utility"] = recommendation_utility(target, prediction)
            if tune_threshold:
                recommendation["validation_tuned_threshold"] = tune_recommendation_threshold(target, prediction)
        else:
            recommendation = {"status": "not_measured_no_rows_with_all_four_benefit_labels", "n": 0}
        metrics["enhancement_benefit"] = {"regression": scalar_metrics,
                                          "recommendation": recommendation,
                                          "complete_four_operator_rows": len(rows["benefit_y"])}
    else:
        metrics["enhancement_benefit"] = {"status": "not_measured_no_measured_benefit_labels", "n": 0}
    return metrics


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    logits = logits.detach().reshape(-1).float()
    labels = labels.detach().reshape(-1).float()
    if logits.numel() < 4 or labels.unique().numel() < 2:
        raise ValueError("temperature calibration needs at least four examples and both labels")
    log_temp = torch.zeros((), device=logits.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=80, line_search_fn="strong_wolfe")
    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        temperature = torch.exp(log_temp).clamp(0.05, 20.0)
        loss = nn.functional.binary_cross_entropy_with_logits(logits / temperature, labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(torch.exp(log_temp.detach()).clamp(0.05, 20.0).cpu())


def train_crn(model: CRN, train_dataset: Any, validation_dataset: Any, output_dir: str | Path,
              *, config: TrainConfig | None = None, device: str = "auto",
              dataset_metadata: Mapping[str, Any] | None = None,
              calibration_dataset: Any | None = None, resume_from: str | Path | None = None) -> dict[str, Any]:
    cfg = config or TrainConfig()
    cfg.validate(); seed_everything(cfg.seed)
    if len(train_dataset) < 2:
        raise ValueError("CRN training requires at least two training claims for batch normalization")
    device_obj = choose_device(device); model.to(device_obj)
    y_train = np.asarray([int(train_dataset[i]["label"]) for i in range(len(train_dataset))], dtype=np.int64)
    pos, neg = int(y_train.sum()), int(len(y_train) - y_train.sum())
    if pos == 0 or neg == 0:
        raise ValueError("CRN training requires both correct and incorrect claim labels")
    positive_weight = torch.tensor([neg / max(pos, 1) if cfg.use_class_weights else 1.0], device=device_obj)
    criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
    optimizer = _optimizer(model, cfg)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=2, factor=0.5)
                 if cfg.scheduler == "reduce_on_plateau" else None)
    start_epoch = 1
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    if resume_from:
        old = load_checkpoint(resume_from, expected_kind="claim_reliability_network", map_location=device_obj)
        model.load_state_dict(old["model_state_dict"])
        if old.get("optimizer_state_dict"):
            optimizer.load_state_dict(old["optimizer_state_dict"])
        if scheduler is not None and old.get("scheduler_state_dict"):
            scheduler.load_state_dict(old["scheduler_state_dict"])
        start_epoch = int(old.get("epoch", 0)) + 1
        source_best = Path(resume_from).resolve().parent / "best.pt"
        if not (out / "best.pt").exists() and source_best.is_file():
            _save_checkpoint(out / "best.pt", load_checkpoint(source_best, expected_kind="claim_reliability_network"))
    train_loader, val_loader = _loader(train_dataset, cfg, shuffle=True), _loader(validation_dataset, cfg, shuffle=False)
    history_path = out / "history.json"
    history: list[dict[str, float]] = json.loads(history_path.read_text(encoding="utf-8")) if resume_from and history_path.is_file() else []
    prior_best = load_checkpoint(out / "best.pt", expected_kind="claim_reliability_network") if (out / "best.pt").is_file() else {}
    best_loss = float(prior_best.get("validation_loss", float("inf")))
    best_epoch, stale = int(prior_best.get("epoch", 0)), 0
    metadata = dict(dataset_metadata or {})
    started = time.time()
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_loss = _epoch_crn(model, train_loader, optimizer, criterion, device_obj, cfg)
        val_loss, val_logits, val_labels = _epoch_crn(model, val_loader, None, criterion, device_obj, cfg, collect=True)
        if scheduler is not None:
            scheduler.step(val_loss)
        history.append({"epoch": float(epoch), "train_loss": train_loss, "validation_loss": val_loss,
                        "learning_rate": float(optimizer.param_groups[0]["lr"])})
        _write_json(out / "history.json", history)
        improved = val_loss < best_loss
        if improved:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            eligible, reasons = _eligibility(metadata)
            temperature = None
            calibration_status = "not_calibrated"
            if calibration_dataset is not None:
                c_logits, c_labels = _predict_crn(model, calibration_dataset, device_obj, cfg.batch_size)
                try:
                    temperature = fit_temperature(torch.tensor(c_logits, device=device_obj),
                                                  torch.tensor(c_labels, device=device_obj))
                    calibration_status = "temperature_scaled_on_separate_calibration_split"
                except ValueError:
                    calibration_status = "calibration_split_insufficient_class_support"
        else:
            stale += 1
            temperature = None
            calibration_status = "not_calibrated_in_last_epoch"
        eligible, reasons = _eligibility(metadata)
        payload = {"checkpoint_schema": CHECKPOINT_SCHEMA, "model_kind": "claim_reliability_network",
                   "config": model.config.to_dict(), "model_state_dict": model.state_dict(),
                   "optimizer_state_dict": optimizer.state_dict(),
                   "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                   "epoch": epoch,
                   "feature_schema": FEATURE_SCHEMA,
                   "feature_names": list(model_feature_names()),
                   "dataset_metadata": metadata, "research_eligible": eligible,
                   "eligibility_reasons": reasons, "training_config": asdict(cfg),
                   "positive_class_weight": float(positive_weight.cpu()),
                   "temperature": temperature, "calibration_status": calibration_status,
                   "validation_loss": val_loss, "best_validation_loss": best_loss,
                   "epochs_since_best": stale,
                   "validation_metrics_uncalibrated": binary_classification_metrics(val_labels,
                                                                                      _sigmoid(val_logits))}
        _save_checkpoint(out / "last.pt", payload)
        if improved:
            _save_checkpoint(out / "best.pt", payload)
        if stale >= cfg.early_stopping_patience:
            break
    best_payload = load_checkpoint(out / "best.pt", expected_kind="claim_reliability_network", map_location=device_obj)
    model.load_state_dict(best_payload["model_state_dict"])
    logits, labels = _predict_crn(model, validation_dataset, device_obj, cfg.batch_size)
    raw_scores = _sigmoid(logits)
    metrics = binary_classification_metrics(labels, raw_scores)
    metrics.update({"best_epoch": best_epoch, "best_validation_loss": best_loss,
                    "epochs_completed": len(history), "device": str(device_obj),
                    "elapsed_seconds": round(time.time() - started, 3),
                    "positive_class_weight": float(positive_weight.cpu()),
                    "research_eligible": _eligibility(metadata)[0],
                    "eligibility_reasons": _eligibility(metadata)[1]})
    _write_json(out / "validation_metrics.json", metrics)
    _history_plot(history, out / "training_curves.png", "CRN training")
    return {"history": history, "metrics": metrics, "checkpoint": str(out / "best.pt")}


def model_feature_names() -> tuple[str, ...]:
    from .features import FEATURE_NAMES
    return FEATURE_NAMES


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _epoch_crn(model: CRN, loader: DataLoader, optimizer: torch.optim.Optimizer | None,
               criterion: nn.Module, device: torch.device, cfg: TrainConfig,
               collect: bool = False) -> Any:
    training = optimizer is not None
    model.train(training); total = 0.0; n = 0; logits_all: list[float] = []; labels_all: list[int] = []
    for batch in loader:
        features = batch["features"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(features)
            loss = criterion(logits, labels)
            if training:
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite CRN loss")
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm); optimizer.step()
        total += float(loss.detach()) * len(features); n += len(features)
        if collect:
            logits_all.extend(logits.detach().cpu().tolist()); labels_all.extend(labels.cpu().numpy().astype(int).tolist())
    if collect:
        return total / max(n, 1), np.asarray(logits_all), np.asarray(labels_all)
    return total / max(n, 1)


@torch.no_grad()
def _predict_crn(model: CRN, dataset: Any, device: torch.device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval(); logits: list[float] = []; labels: list[int] = []
    for batch in loader:
        logits.extend(model(batch["features"].to(device)).detach().cpu().tolist())
        labels.extend(batch["label"].cpu().numpy().astype(int).tolist())
    return np.asarray(logits), np.asarray(labels)

