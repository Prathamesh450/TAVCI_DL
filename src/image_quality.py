"""Image-quality indicators (supporting evidence only, not proof of caption correctness)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict

import cv2
import numpy as np

from .image_enhancement import to_gray


@dataclass
class QualityMetrics:
    mean_brightness: float      # mean grey level, 0-255
    contrast: float             # std-dev of grey levels (RMS contrast)
    sharpness: float            # variance of the Laplacian (higher = sharper)
    noise_sigma: float          # Immerkaer noise std-dev estimate (grey levels)
    clipped_fraction: float     # fraction of pixels saturated at 0 or 255

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Fast noise standard-deviation estimate (Immerkaer, 1996).

    Convolves with a Laplacian-difference mask that cancels image structure
    for locally planar regions, then converts the mean absolute response to
    a Gaussian sigma. Textured images are over-estimated, so treat the value
    as a relative indicator.
    """
    g = gray.astype(np.float32)
    h, w = g.shape
    if h < 3 or w < 3:
        return 0.0
    mask = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    conv = cv2.filter2D(g, cv2.CV_32F, mask, borderType=cv2.BORDER_REPLICATE)
    conv = conv[1:-1, 1:-1]
    sigma = math.sqrt(math.pi / 2.0) * float(np.abs(conv).sum()) / (6.0 * (w - 2) * (h - 2))
    return float(sigma)


def compute_quality(rgb: np.ndarray) -> QualityMetrics:
    gray = to_gray(rgb)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clipped = float(np.mean((gray <= 0) | (gray >= 255)))
    return QualityMetrics(
        mean_brightness=float(gray.mean()),
        contrast=float(gray.std()),
        sharpness=lap_var,
        noise_sigma=estimate_noise_sigma(gray),
        clipped_fraction=clipped,
    )


def enhancement_severity(original: np.ndarray, enhanced: np.ndarray) -> float:
    """Heuristic 0-1 measure of how strongly an enhancement altered the pixels.

    severity = 0.4 * MAE/40  +  0.3 * extra_clipping/0.05  +  0.3 * |log2 sharpness ratio|/3
    each term clipped to [0, 1]. The scales (40 grey levels, 5 % extra
    saturation, 8x sharpness change) denote a clearly aggressive edit.
    It measures *magnitude of change*, not whether the change is good or bad.
    """
    if original.shape != enhanced.shape:
        raise ValueError("original and enhanced images must have the same shape")
    go, ge = to_gray(original), to_gray(enhanced)
    mae = float(np.mean(np.abs(go.astype(np.float32) - ge.astype(np.float32))))
    mae_n = min(1.0, mae / 40.0)

    qo, qe = compute_quality(original), compute_quality(enhanced)
    clip_n = min(1.0, max(0.0, qe.clipped_fraction - qo.clipped_fraction) / 0.05)
    ratio = math.log2((qe.sharpness + 1.0) / (qo.sharpness + 1.0))
    sharp_n = min(1.0, abs(ratio) / 3.0)
    return float(0.4 * mae_n + 0.3 * clip_n + 0.3 * sharp_n)


def psnr(original: np.ndarray, enhanced: np.ndarray) -> float:
    """Peak signal-to-noise ratio between two images (dB); inf if identical."""
    mse = float(np.mean((original.astype(np.float64) - enhanced.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / mse)
