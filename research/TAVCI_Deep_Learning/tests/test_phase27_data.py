from __future__ import annotations

from PIL import Image
import numpy as np
import pytest

from research.TAVCI_Deep_Learning.data import degrade_rgb, measured_benefit, split_group


def test_seeded_degradation_is_reproducible_and_source_is_unchanged():
    image = Image.new("RGB", (64, 48), (120, 100, 80))
    original = np.asarray(image).copy()
    first, params_a = degrade_rgb(image, "noisy", 0.5, seed=123)
    second, params_b = degrade_rgb(image, "noisy", 0.5, seed=123)
    assert np.array_equal(np.asarray(first), np.asarray(second))
    assert params_a == params_b
    assert np.array_equal(np.asarray(image), original)


def test_group_split_is_deterministic_and_has_calibration_bucket():
    assert split_group("image-family-1", seed=3) == split_group("image-family-1", seed=3)
    assert split_group("image-family-1", seed=3, ratios=(0.6, 0.15, 0.1, 0.15)) in {
        "train", "validation", "calibration", "test"}


def test_benefit_uses_measured_deltas_and_rejects_invalid_scores():
    assert measured_benefit(0.5, 0.6, 0.7, 0.8) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        measured_benefit(0.5, 0.6, 1.2, 0.8)
