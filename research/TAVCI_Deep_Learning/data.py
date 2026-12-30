"""Deterministic degradation data, grouped splits, and versioned datasets."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

from .features import FEATURE_NAMES, FEATURE_SCHEMA, features_to_array
from .models import DEGRADATION_CLASSES, ENHANCEMENTS


DATASET_SCHEMA = "tavci-dacnn-sample-v1"
SPLIT_SCHEMA = "tavci-group-split-v1"
DEGRADATION_TO_ID = {name: index for index, name in enumerate(DEGRADATION_CLASSES)}


def severity_parameters(kind: str, severity: float, rng: np.random.Generator) -> dict[str, Any]:
    """Map the normalized severity coordinate to documented corruption parameters."""
    s = float(severity)
    if not math.isfinite(s) or not 0.0 <= s <= 1.0:
        raise ValueError("severity must be finite and in [0, 1]")
    if kind == "noisy":
        noise_kind = str(rng.choice(("gaussian", "poisson")))
        return {"noise_kind": noise_kind,
                "sigma": round(5.0 + 30.0 * s, 4),
                "poisson_scale": round(0.08 + 0.92 * s, 4)}
    if kind == "low_light":
        return {"gamma": round(1.0 + 2.0 * s, 4), "gain": round(1.0 - 0.35 * s, 4)}
    if kind == "blurred":
        blur_kind = str(rng.choice(("gaussian", "motion")))
        return {"blur_kind": blur_kind,
                "sigma": round(0.3 + 2.7 * s, 4),
                "motion_length": int(3 + 14 * s) | 1}
    if kind == "low_contrast":
        return {"contrast_factor": round(1.0 - 0.7 * s, 4)}
    if kind == "clean":
        return {}
    raise ValueError(f"unknown degradation type {kind!r}")


def degrade_rgb(image: Image.Image, kind: str, severity: float, seed: int) -> tuple[Image.Image, dict[str, Any]]:
    """Apply a seeded degradation while retaining the original image unchanged."""
    rgb = image.convert("RGB")
    params = severity_parameters(kind, severity, np.random.default_rng(seed))
    x = np.asarray(rgb, dtype=np.float32)
    rng = np.random.default_rng(seed)
    if kind == "clean":
        y = x.copy()
    elif kind == "noisy" and params["noise_kind"] == "gaussian":
        y = x + rng.normal(0.0, params["sigma"], x.shape)
    elif kind == "noisy":
        scale = params["poisson_scale"] * 255.0
        lam = np.clip(x / 255.0 * scale, 0.0, None)
        y = rng.poisson(lam).astype(np.float32) / scale * 255.0
    elif kind == "low_light":
        y = np.power(np.clip(x / 255.0, 0.0, 1.0), params["gamma"]) * params["gain"] * 255.0
    elif kind == "blurred" and params["blur_kind"] == "gaussian":
        y = np.asarray(rgb.filter(ImageFilter.GaussianBlur(params["sigma"])), dtype=np.float32)
    elif kind == "blurred":
        length = params["motion_length"]
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0 / length
        import cv2
        y = cv2.filter2D(np.asarray(rgb), -1, kernel).astype(np.float32)
    elif kind == "low_contrast":
        y = (x - 127.5) * params["contrast_factor"] + 127.5
    else:
        raise ValueError(f"unsupported degradation type {kind!r}")
    result = Image.fromarray(np.clip(y, 0, 255).astype(np.uint8), mode="RGB")
    return result, params


def split_group(group_id: str, *, seed: int = 42,
                ratios: tuple[float, ...] = (0.70, 0.15, 0.15)) -> str:
    """Stable grouped assignment: 70/15/15 or train/validation/calibration/test."""
    if len(ratios) not in (3, 4) or any(x <= 0 for x in ratios) or abs(sum(ratios) - 1.0) > 1e-8:
        raise ValueError("split ratios must contain three or four positive values summing to one")
    digest = hashlib.sha256(f"{seed}|{group_id}".encode("utf-8")).digest()
    point = int.from_bytes(digest[:8], "big") / float(2**64)
    names = ("train", "validation", "test") if len(ratios) == 3 else ("train", "validation", "calibration", "test")
    edge = 0.0
    for name, ratio in zip(names, ratios):
        edge += ratio
        if point < edge:
            return name
    return names[-1]


def image_tensor(image: Image.Image, size: int = 160) -> torch.Tensor:
    if size < 32:
        raise ValueError("image size must be at least 32 pixels")
    im = image.convert("RGB")
    im.thumbnail((size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"expected an object at {path}:{line_number}")
            rows.append(row)
    return rows


class DACNNDataset(Dataset):
    def __init__(self, manifest: str | Path, *, split: str | None = None, image_size: int = 160,
                 image_root: str | Path | None = None, cache_images: bool = False) -> None:
        self.path = Path(manifest).resolve()
        self.root = self.path.parent
        self.image_root = Path(image_root).resolve() if image_root is not None else self.root
        rows = read_jsonl(self.path)
        self.rows = [r for r in rows if split is None or r.get("split") == split]
        self.image_size = image_size
        self.cache_images = bool(cache_images)
        self._image_cache: dict[str, torch.Tensor] = {}
        if not self.rows:
            raise ValueError(f"no DA-CNN rows selected from {self.path} (split={split!r})")
        for row in self.rows:
            if row.get("schema") != DATASET_SCHEMA:
                raise ValueError("unsupported DA-CNN manifest schema")
            if row.get("degradation_type") not in DEGRADATION_TO_ID:
                raise ValueError("invalid degradation label in manifest")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        image_path = (self.image_root / row["image_path"]).resolve()
        if self.image_root not in image_path.parents and image_path != self.image_root:
            raise ValueError("manifest image path escapes the selected image root")
        cache_key = str(image_path)
        if self.cache_images and cache_key in self._image_cache:
            image = self._image_cache[cache_key].to(torch.float32).div_(255.0).sub_(0.5).div_(0.5)
        else:
            with Image.open(image_path) as opened:
                image = image_tensor(opened, self.image_size)
            if self.cache_images:
                # Keep one resized RGB copy per path in byte form rather than
                # retaining a full float tensor for every sample in RAM.
                pixels = image.add(1.0).mul(127.5).round().clamp_(0, 255).to(torch.uint8).contiguous()
                self._image_cache[cache_key] = pixels
        benefits = row.get("enhancement_benefits") or {}
        benefit_values = [benefits.get(name) for name in ENHANCEMENTS]
        benefit_mask = torch.tensor([x is not None and math.isfinite(float(x)) for x in benefit_values], dtype=torch.bool)
        benefit_tensor = torch.tensor([0.0 if x is None else max(-1.0, min(1.0, float(x)))
                                       for x in benefit_values], dtype=torch.float32)
        return {"image": image,
                "degradation_label": torch.tensor(DEGRADATION_TO_ID[row["degradation_type"]], dtype=torch.long),
                "severity": torch.tensor(float(row["severity"]), dtype=torch.float32),
                "benefits": benefit_tensor,
                "benefit_mask": benefit_mask,
                "source_image_id": str(row["source_image_id"]),
                "image_family": str(row.get("image_family", row["source_image_id"]))}


class CRNDataset(Dataset):
    def __init__(self, manifest: str | Path, *, split: str | None = None) -> None:
        self.path = Path(manifest)
        rows = read_jsonl(self.path)
        self.rows = [r for r in rows if split is None or r.get("split") == split]
        if not self.rows:
            raise ValueError(f"no CRN rows selected from {self.path} (split={split!r})")
        if any(r.get("feature_schema") != FEATURE_SCHEMA for r in self.rows):
            raise ValueError("unsupported CRN feature schema")
        for row in self.rows:
            if row.get("label") not in (0, 1):
                raise ValueError("CRN labels must be binary; unresolved claims must be excluded")
            features_to_array(row["features"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {"features": torch.from_numpy(features_to_array(row["features"])),
                "label": torch.tensor(float(row["label"]), dtype=torch.float32),
                "source_image_id": str(row["source_image_id"]),
                "image_family": str(row.get("image_family", row["source_image_id"]))}


def assert_group_split_disjoint(rows: Sequence[Mapping[str, Any]], split_key: str = "split") -> None:
    """Reject leakage of source image IDs or image families across splits."""
    by_split: dict[str, set[str]] = {}
    for row in rows:
        split = str(row[split_key])
        by_split.setdefault(split, set()).add("image:" + str(row["source_image_id"]))
        family = str(row.get("image_family", ""))
        if family:
            by_split[split].add("family:" + family)
    names = sorted(by_split)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            overlap = by_split[left] & by_split[right]
            if overlap:
                raise ValueError(f"split leakage between {left} and {right}: {sorted(overlap)[:5]}")


def measured_benefit(object_f1_before: float, clip_before: float,
                     object_f1_after: float, clip_after: float) -> float:
    """Predeclared equal-weight measured delta; it does not invent proxy observations."""
    values = (object_f1_before, clip_before, object_f1_after, clip_after)
    if any(not math.isfinite(float(x)) or not 0.0 <= float(x) <= 1.0 for x in values):
        raise ValueError("measured object F1 and CLIP scores must be finite values in [0, 1]")
    return 0.5 * ((float(object_f1_after) - float(object_f1_before))
                  + (float(clip_after) - float(clip_before)))

