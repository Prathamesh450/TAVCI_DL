"""Seeded, controlled image degradations.

Used to test whether the system's *claims* stay the same when the same scene is degraded and then enhanced:
the clean image is the reference, so any claim that appears only after degradation/enhancement is suspect.
All functions are deterministic given ``seed`` and return a new RGB image (the input is never modified).
"""
from __future__ import annotations

import io
from typing import Callable, Dict, Optional

import cv2
import numpy as np
from PIL import Image


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def gaussian_noise(img: Image.Image, sigma: float = 20.0, seed: int = 0) -> Image.Image:
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    a = a + _rng(seed).normal(0.0, sigma, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def gaussian_blur(img: Image.Image, sigma: float = 2.0, seed: int = 0) -> Image.Image:
    a = cv2.GaussianBlur(np.asarray(img.convert("RGB")), (0, 0), sigma)
    return Image.fromarray(a)


def motion_blur(img: Image.Image, length: int = 15, seed: int = 0) -> Image.Image:
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0 / length
    return Image.fromarray(cv2.filter2D(np.asarray(img.convert("RGB")), -1, k))


def low_light(img: Image.Image, gamma: float = 2.2, gain: float = 0.45, seed: int = 0) -> Image.Image:
    a = (np.asarray(img.convert("RGB")).astype(np.float32) / 255.0) ** gamma * gain
    return Image.fromarray(np.clip(a * 255.0, 0, 255).astype(np.uint8))


def low_contrast(img: Image.Image, factor: float = 0.4, seed: int = 0) -> Image.Image:
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    return Image.fromarray(np.clip((a - 128.0) * factor + 128.0, 0, 255).astype(np.uint8))


def jpeg(img: Image.Image, quality: int = 10, seed: int = 0) -> Image.Image:
    b = io.BytesIO()
    img.convert("RGB").save(b, "JPEG", quality=quality)
    b.seek(0)
    return Image.open(b).convert("RGB")


def downscale_upscale(img: Image.Image, factor: float = 0.25, seed: int = 0) -> Image.Image:
    w, h = img.size
    small = img.convert("RGB").resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def occlusion(img: Image.Image, frac: float = 0.15, seed: int = 0) -> Image.Image:
    """Black rectangle covering ``frac`` of the area at a seeded position (a destroyed region, not a plausible fill)."""
    a = np.asarray(img.convert("RGB")).copy()
    h, w = a.shape[:2]
    s = float(np.sqrt(frac))
    bw, bh = int(w * s), int(h * s)
    r = _rng(seed)
    x0, y0 = int(r.integers(0, max(1, w - bw))), int(r.integers(0, max(1, h - bh)))
    a[y0:y0 + bh, x0:x0 + bw] = 0
    return Image.fromarray(a)


DEGRADATIONS: Dict[str, Callable[..., Image.Image]] = {
    "noise": gaussian_noise, "blur": gaussian_blur, "motion_blur": motion_blur, "low_light": low_light,
    "low_contrast": low_contrast, "jpeg": jpeg, "low_resolution": downscale_upscale, "occlusion": occlusion,
}


def degrade(img: Image.Image, kind: str, seed: int = 0, **params) -> Image.Image:
    if kind not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {kind!r}; choose from {sorted(DEGRADATIONS)}")
    return DEGRADATIONS[kind](img, seed=seed, **params)


def degradation_grid(img: Image.Image, seed: int = 0) -> Dict[str, Image.Image]:
    """One image per degradation type at a default moderate severity (+ a 'clean' reference)."""
    out = {"clean": img.convert("RGB")}
    out.update({k: degrade(img, k, seed) for k in DEGRADATIONS})
    return out
