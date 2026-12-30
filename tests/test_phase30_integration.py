from __future__ import annotations

import torch
import pytest

from research.TAVCI_Deep_Learning.features import FEATURE_NAMES, FEATURE_SCHEMA
from research.TAVCI_Deep_Learning.integration import CRNInference
from research.TAVCI_Deep_Learning.models import CRN, CRNConfig
from research.TAVCI_Deep_Learning.training import CHECKPOINT_SCHEMA
from src.tavci import ClaimOccurrence, ClaimTrajectory
from src.text_matching import TextMatcher
from src.vision_types import Claim, K_OBJECT


def _weak_checkpoint(path):
    config = CRNConfig(input_dim=len(FEATURE_NAMES), hidden_dims=(8,), dropout=0.0)
    model = CRN(config)
    torch.save({
        "checkpoint_schema": CHECKPOINT_SCHEMA,
        "model_kind": "claim_reliability_network",
        "config": config.to_dict(),
        "model_state_dict": model.state_dict(),
        "feature_schema": FEATURE_SCHEMA,
        "feature_names": list(FEATURE_NAMES),
        "dataset_metadata": {"label_sources": ["ai_visual_annotator_phase30"]},
        "research_eligible": False,
        "eligibility_reasons": ["labels are AI visual annotations"],
        "temperature": None,
        "calibration_status": "not_calibrated",
    }, path)


def test_ai_weak_checkpoint_requires_both_explicit_experimental_overrides(tmp_path):
    checkpoint = tmp_path / "phase30_weak.pt"
    _weak_checkpoint(checkpoint)

    with pytest.raises(ValueError, match="checkpoint refused"):
        CRNInference.from_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="lacks held-out temperature calibration"):
        CRNInference.from_checkpoint(checkpoint, allow_ineligible=True)

    loaded = CRNInference.from_checkpoint(
        checkpoint, allow_ineligible=True, allow_uncalibrated=True)
    assert loaded.crn_checkpoint["dataset_metadata"]["label_sources"] == ["ai_visual_annotator_phase30"]
    assert loaded.probability_calibrated is False


def test_crn_prioritizes_transformed_claim_without_assigning_a_verdict(tmp_path):
    checkpoint = tmp_path / "phase30_weak.pt"
    _weak_checkpoint(checkpoint)
    ranker = CRNInference.from_checkpoint(
        checkpoint, allow_ineligible=True, allow_uncalibrated=True)

    claim = Claim("claim-1", "a dog", K_OBJECT, "dog", "dog", candidate="gamma")
    trajectory = ClaimTrajectory(
        group_id="g1",
        semantic_slot={"kind": K_OBJECT, "subject": "dog", "property": "object"},
        occurrences=[ClaimOccurrence(claim, None, "gamma", "g1")],
        state="transformation_dependent",
    )
    selected, pool = ranker.rank_targeted_claims(
        trajectories=[trajectory], original_verdicts=[], limit=1, detections=[],
        matcher=TextMatcher(), original_claims=[], all_views=["original", "gamma"],
        detector_available=False)

    assert len(selected) == len(pool) == 1
    assert selected[0]["selector_strategy"] == "deep_learning_crn"
    assert selected[0]["claim"].assertion_key == claim.assertion_key
    assert selected[0]["original_verdict"] is None
    assert "inspection_completed" not in selected[0]
    assert selected[0]["crn_probability_calibrated"] is False
