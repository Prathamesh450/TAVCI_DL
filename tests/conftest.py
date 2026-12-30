"""Shared fixtures. No test downloads a model or touches the network."""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import cv2
import numpy as np
import pytest
from PIL import Image

from src.reliability_analyzer import CandidateSignals


@pytest.fixture
def scene_rgb() -> np.ndarray:
    """Clean synthetic scene (uint8 RGB)."""
    img = np.full((180, 240, 3), (70, 80, 100), np.uint8)
    cv2.rectangle(img, (30, 30), (120, 130), (200, 90, 60), -1)
    cv2.circle(img, (180, 90), 40, (50, 170, 220), -1)
    return img


@pytest.fixture
def noisy_rgb(scene_rgb) -> np.ndarray:
    rng = np.random.default_rng(0)
    return np.clip(scene_rgb + rng.normal(0, 15, scene_rgb.shape), 0, 255).astype(np.uint8)


@pytest.fixture
def pil_scene(noisy_rgb) -> Image.Image:
    return Image.fromarray(noisy_rgb)


class FakeScorer:
    """Image-text scorer returning preset cosines (substring match), 0.20 otherwise."""

    def __init__(self, table: Optional[Dict[str, float]] = None, default: float = 0.20) -> None:
        self.table, self.default = table or {}, default

    def embed_image(self, image):  # noqa: ARG002
        return np.ones(4, dtype=np.float32) / 2.0

    def text_cosines(self, image_embedding, texts: Sequence[str]):  # noqa: ARG002
        out = []
        for t in texts:
            hits = [v for k, v in self.table.items() if k in t]
            out.append(hits[0] if hits else self.default)
        return np.asarray(out, dtype=np.float64)


def make_sig(key: str, caption: str, clip: Optional[float], agreement: float = 0.9,
             sensitivity: float = 0.0, severity: float = 0.0, **kw) -> CandidateSignals:
    return CandidateSignals(key=key, caption=caption, clip_cosine=clip, agreement=agreement,
                            sensitivity=sensitivity, severity=severity, **kw)


# --------------------------------------------------------------------------- #
# Markers for tests that need things a fresh checkout does not have
# --------------------------------------------------------------------------- #
def pytest_collection_modifyitems(config, items):  # noqa: D401
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    have_data = any((root / "data" / "images").glob("*.jpg"))
    run_weights = os.environ.get("EAIC_RUN_WEIGHT_TESTS") == "1"
    try:
        import torch
        have_gpu = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        have_gpu = False
    for item in items:
        if "needs_weights" in item.keywords and not run_weights:
            item.add_marker(pytest.mark.skip(reason="real-weight test: set EAIC_RUN_WEIGHT_TESTS=1 (downloads models)"))
        if "needs_gpu" in item.keywords and not have_gpu:
            item.add_marker(pytest.mark.skip(reason="no CUDA device"))
        if "needs_data" in item.keywords and not have_data:
            item.add_marker(pytest.mark.skip(reason="Flickr8k data not present under data/images"))
