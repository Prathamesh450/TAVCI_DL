from __future__ import annotations

import numpy as np
import pytest
import torch

from research.TAVCI_Deep_Learning.features import FEATURE_NAMES, FEATURE_SCHEMA, build_crn_features, features_to_array
from research.TAVCI_Deep_Learning.metrics import binary_classification_metrics, multiclass_metrics, ranking_metrics, recall_at_k, roc_auc
from research.TAVCI_Deep_Learning.models import CRN, CRNConfig, DACNN, DACNNConfig, recommended_transformations
from research.TAVCI_Deep_Learning.integration import DeepLearningTAVCI
from src.tavci import ClaimOccurrence, ClaimTrajectory
from src.vision_types import Claim


def test_dacnn_has_three_heads_and_finite_gradients():
    model = DACNN(DACNNConfig(widths=(8, 12, 16, 24), dropout=0.0))
    x = torch.randn(3, 3, 64, 64)
    out = model(x)
    loss = (out["degradation_logits"].square().mean() + out["severity"].mean()
            + out["enhancement_benefit"].square().mean())
    loss.backward()
    assert out["degradation_logits"].shape == (3, 5)
    assert out["severity"].shape == (3,)
    assert out["enhancement_benefit"].shape == (3, 4)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_crn_returns_one_logit_per_claim():
    model = CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(16, 8), dropout=0.0))
    logits = model(torch.randn(5, len(FEATURE_NAMES)))
    assert logits.shape == (5,)
    assert torch.isfinite(logits).all()


def test_empty_dacnn_recommendation_means_no_enhancement():
    assert recommended_transformations({name: -0.1 for name in
        ("denoising", "sharpening", "brightness_contrast", "gamma")}) == []


def test_crn_missing_evidence_is_explicit_not_negative():
    class Claim:
        assertion_key = "claim-1"
        kind = "object"
        subject = "bicycle"
        value = ""
    class Occurrence:
        claim = Claim()
        view = "sharpened"
    class Trajectory:
        group_id = "g1"
        occurrences = [Occurrence()]
        state = "transformation_dependent"
    features = build_crn_features(claim=Claim(), trajectory=Trajectory(),
        all_views=("original", "sharpened"), original_claims=[], original_verdict=None,
        detections=[], matcher=None, degradation_type="blurred", degradation_severity=0.6)
    arr = features_to_array(features)
    assert arr.shape == (len(FEATURE_NAMES),)
    assert features["detector_missing"] == 1.0
    assert features["clip_missing"] == 1.0
    assert features["ocr_missing"] == 0.0
    assert features["degradation_blurred"] == 1.0
    unknown = build_crn_features(claim=Claim(), trajectory=Trajectory(), all_views=("original",),
        original_claims=[], original_verdict=None, detections=[], matcher=None)
    assert unknown["degradation_unknown"] == 1.0 and unknown["degradation_missing"] == 1.0
    assert FEATURE_SCHEMA == "tavci-crn-features-v2"


def test_metric_functions_cover_degenerate_class_cases():
    metrics = binary_classification_metrics([0, 0, 1, 1], [0.1, 0.4, 0.6, 0.9])
    assert metrics["accuracy"] == 1.0
    assert metrics["pr_auc_average_precision"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert roc_auc([1, 1], [0.2, 0.8]) is None
    assert multiclass_metrics([0, 1], [0, 1], 2)["accuracy"] == 1.0
    assert recall_at_k([0, 1, 1, 0], [0.1, 0.9, 0.3, 0.2], 1)["recall_at_k"] == 0.5
    assert ranking_metrics([0, 1, 1, 0], [0.1, 0.9, 0.3, 0.2], budget_fractions=(0.25,))["recall_at_inspection_budgets"]["25%"]["recall_at_k"] == 0.5


def test_deep_learning_ranker_only_adds_preinspection_probability_and_features():
    claim = Claim(id="t1", text="There is a dog.", kind="object", subject="dog", candidate="sharpened")
    trajectory = ClaimTrajectory("g0001", {"kind": "object", "subject": "dog"},
        [ClaimOccurrence(claim, None, "sharpened", "g0001")], "transformation_dependent")
    controller = DeepLearningTAVCI(
        DACNN(DACNNConfig(widths=(8, 12, 16, 24))),
        CRN(CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(8,), dropout=0.0)),
        da_checkpoint={}, crn_checkpoint={"temperature": 1.2}, device="cpu")
    controller.last_degradation = {"degradation_class": "blurred", "degradation_severity": 0.4}
    selected, pool = controller.rank_targeted_claims(
        trajectories=[trajectory], original_verdicts=[], limit=1, detections=[], matcher=None,
        original_claims=[], all_views=("original", "sharpened"), detector_available=False)
    assert len(selected) == len(pool) == 1
    assert selected[0]["selector_strategy"] == "deep_learning_crn"
    assert isinstance(selected[0]["legacy_tavci_priority"], float)
    assert 0.0 <= selected[0]["crn_error_probability"] <= 1.0
    assert selected[0]["deep_learning_features"]["detector_missing"] == 1.0
    assert selected[0]["deep_learning_features"]["degradation_blurred"] == 1.0
    assert not selected[0].get("inspection_completed", False)
