from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from research.TAVCI_Deep_Learning.features import FEATURE_NAMES
from research.TAVCI_Deep_Learning.models import CRN, CRNConfig, DACNN, DACNNConfig
from research.TAVCI_Deep_Learning.training import TrainConfig, load_checkpoint, train_crn, train_dacnn


class TinyDA:
    def __init__(self, n: int = 6) -> None:
        self.rows = [{"enhancement_benefits": {"denoising": 0.1, "sharpening": -0.1,
                                                "brightness_contrast": 0.05, "gamma": 0.0}}
                     for _ in range(n)]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        return {"image": torch.randn(3, 64, 64), "degradation_label": torch.tensor(i % 5),
                "severity": torch.tensor((i % 4) / 4.0),
                "benefits": torch.tensor([0.1, -0.1, 0.05, 0.0]),
                "benefit_mask": torch.ones(4, dtype=torch.bool)}


class TinyCRN:
    def __init__(self, n: int = 12) -> None:
        self.rows = [{"label": i % 2, "features": {}} for i in range(n)]
    def __len__(self): return len(self.rows)
    def __getitem__(self, i):
        features = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        features[i % len(FEATURE_NAMES)] = float(i % 2)
        return {"features": torch.from_numpy(features), "label": torch.tensor(float(i % 2))}


def test_dacnn_training_updates_parameters_and_checkpoint_is_ineligible(tmp_path: Path):
    torch.manual_seed(5)
    model = DACNN(DACNNConfig(widths=(8, 12, 16, 24), dropout=0.0))
    before = next(model.parameters()).detach().clone()
    result = train_dacnn(model, TinyDA(), TinyDA(), tmp_path / "da",
        config=TrainConfig(epochs=2, batch_size=2, learning_rate=0.01, early_stopping_patience=2),
        device="cpu", dataset_metadata={"synthetic_smoke": True})
    after = next(model.parameters()).detach()
    assert not torch.equal(before, after)
    checkpoint = load_checkpoint(result["checkpoint"], expected_kind="da_cnn")
    assert checkpoint["research_eligible"] is False
    assert checkpoint["benefit_label_count_train"] == 24
    assert checkpoint["best_validation_metrics"]["enhancement_benefit"]["regression"]["n"] > 0
    with pytest.raises(ValueError, match="checkpoint refused"):
        load_checkpoint(result["checkpoint"], expected_kind="da_cnn", require_research_eligible=True)


def test_crn_training_updates_parameters_and_calibrates_on_separate_rows(tmp_path: Path):
    torch.manual_seed(7)
    model = CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), dropout=0.0))
    before = next(model.parameters()).detach().clone()
    cfg = TrainConfig(epochs=2, batch_size=4, learning_rate=0.01, early_stopping_patience=2)
    result = train_crn(model, TinyCRN(), TinyCRN(), tmp_path / "crn", config=cfg,
        device="cpu", dataset_metadata={"synthetic_labels": True}, calibration_dataset=TinyCRN())
    assert not torch.equal(before, next(model.parameters()).detach())
    checkpoint = load_checkpoint(result["checkpoint"], expected_kind="claim_reliability_network")
    assert checkpoint["research_eligible"] is False
    assert checkpoint["temperature"] is not None
    assert checkpoint["calibration_status"] == "temperature_scaled_on_separate_calibration_split"


def test_dacnn_resume_restores_optimizer_and_advances_epoch(tmp_path: Path):
    cfg = TrainConfig(epochs=1, batch_size=2, learning_rate=0.01, early_stopping_patience=3)
    first = train_dacnn(DACNN(DACNNConfig(widths=(8, 12, 16, 24), dropout=0.0)),
        TinyDA(), TinyDA(), tmp_path / "resume_da", config=cfg, device="cpu",
        dataset_metadata={"synthetic_smoke": True})
    cfg.epochs = 2
    second = train_dacnn(DACNN(DACNNConfig(widths=(8, 12, 16, 24), dropout=0.0)),
        TinyDA(), TinyDA(), tmp_path / "resume_da", config=cfg, device="cpu",
        dataset_metadata={"synthetic_smoke": True}, resume_from=tmp_path / "resume_da" / "last.pt")
    checkpoint = load_checkpoint(tmp_path / "resume_da" / "last.pt", expected_kind="da_cnn")
    assert checkpoint["epoch"] == 2
    assert len(second["history"]) == 2


def test_crn_resume_restores_optimizer_and_advances_epoch(tmp_path: Path):
    cfg = TrainConfig(epochs=1, batch_size=4, learning_rate=0.01, early_stopping_patience=3)
    first = train_crn(CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), dropout=0.0)),
        TinyCRN(), TinyCRN(), tmp_path / "resume_crn", config=cfg, device="cpu",
        dataset_metadata={"synthetic_labels": True}, calibration_dataset=TinyCRN())
    cfg.epochs = 2
    second = train_crn(CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), dropout=0.0)),
        TinyCRN(), TinyCRN(), tmp_path / "resume_crn", config=cfg, device="cpu",
        dataset_metadata={"synthetic_labels": True}, calibration_dataset=TinyCRN(),
        resume_from=tmp_path / "resume_crn" / "last.pt")
    checkpoint = load_checkpoint(tmp_path / "resume_crn" / "last.pt", expected_kind="claim_reliability_network")
    assert checkpoint["epoch"] == 2
    assert len(second["history"]) == 2
