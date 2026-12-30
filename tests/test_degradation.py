import numpy as np
import pytest
from PIL import Image

from src.image_degradation import DEGRADATIONS, degrade, degradation_grid


@pytest.fixture
def img():
    return Image.effect_noise((96, 80), 40).convert("RGB")


def test_deterministic_and_non_mutating(img):
    before = np.asarray(img).copy()
    for k in DEGRADATIONS:
        a, b = degrade(img, k, seed=3), degrade(img, k, seed=3)
        assert np.array_equal(np.asarray(a), np.asarray(b)) and a.size == img.size
    assert np.array_equal(before, np.asarray(img))


def test_seed_changes_stochastic_degradations(img):
    assert not np.array_equal(np.asarray(degrade(img, "noise", 1)), np.asarray(degrade(img, "noise", 2)))
    assert not np.array_equal(np.asarray(degrade(img, "occlusion", 1)), np.asarray(degrade(img, "occlusion", 2)))


def test_each_degradation_actually_degrades(img):
    ref = np.asarray(img).astype(float)
    for k in DEGRADATIONS:
        d = np.asarray(degrade(img, k, 0)).astype(float)
        assert np.abs(d - ref).mean() > 1.0, k
    assert np.asarray(degrade(img, "low_light")).mean() < ref.mean()
    assert np.asarray(degrade(img, "low_contrast")).std() < ref.std()
    assert np.asarray(degrade(img, "blur")).std() < ref.std()


def test_unknown_kind_and_grid(img):
    with pytest.raises(ValueError):
        degrade(img, "sepia")
    g = degradation_grid(img)
    assert "clean" in g and len(g) == len(DEGRADATIONS) + 1
