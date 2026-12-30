"""Multi-scale visual inspection planning.

Views of one image:

* ``global``  - the whole image, resized to the model's working resolution.
* ``hires``   - the whole image at a larger working resolution (only when the original is larger).
* ``tile``    - overlapping tiles of a large image, **ranked by information density**; only the top ones are kept.
* ``region``  - a context-preserving crop around an object/ambiguity (from a detector, a grounding
  model or boxes a model returned - never invented).

Crops are expensive (each is a model call), so selection is adaptive and capped
(:func:`plan_views`): ambiguous and small objects first, near-duplicates removed, hard ``max_regions`` limit.
Every view remembers its box in ORIGINAL-image pixels so evidence can be mapped back.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .vision_types import BBox, Detection


@dataclass
class View:
    id: str
    kind: str                       # global | hires | tile | region
    box: BBox                       # crop box in ORIGINAL-image pixels
    image: Image.Image
    reason: str
    priority: float = 0.0
    focus: Optional[BBox] = None    # the object box inside the crop (original coords), if any
    label: str = ""                 # what the crop is about (e.g. detector label); never shown to blind probes

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "box": self.box.to_list(), "reason": self.reason,
                "priority": round(self.priority, 3), "size": list(self.image.size),
                "focus": self.focus.to_list() if self.focus else None, "label": self.label}


# --------------------------------------------------------------------------- #
# Image statistics
# --------------------------------------------------------------------------- #
def visual_complexity(img: Image.Image) -> float:
    """0-1 estimate of how much structure the image holds (edge density + grey-level entropy)."""
    g = cv2.cvtColor(np.asarray(img.convert("RGB").resize((256, 256))), cv2.COLOR_RGB2GRAY)
    edges = float(np.mean(cv2.Canny(g, 80, 160) > 0))
    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    ent = float(-(p * np.log2(p)).sum()) / 8.0
    return float(min(1.0, 0.5 * min(1.0, edges * 6.0) + 0.5 * ent))


def detail_score(img: Image.Image, box: BBox) -> float:
    """Information density of a region: mean gradient magnitude on a normalised patch."""
    c = img.crop((int(box.x0), int(box.y0), int(math.ceil(box.x1)), int(math.ceil(box.y1))))
    if min(c.size) < 4:
        return 0.0
    g = cv2.cvtColor(np.asarray(c.convert("RGB").resize((96, 96))), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)) / 255.0)


# --------------------------------------------------------------------------- #
# Views
# --------------------------------------------------------------------------- #
def resized(img: Image.Image, max_side: int) -> Image.Image:
    if max(img.size) <= max_side:
        return img.copy()
    s = max_side / float(max(img.size))
    return img.resize((max(1, round(img.width * s)), max(1, round(img.height * s))), Image.LANCZOS)


def tile_boxes(w: int, h: int, tile_px: int = 1024, overlap: float = 0.15) -> List[BBox]:
    """Overlapping grid covering the image. A single tile (the whole image) if it already fits."""
    if max(w, h) <= tile_px:
        return [BBox(0, 0, w, h)]
    step = max(1, int(tile_px * (1 - overlap)))
    xs = list(range(0, max(1, w - tile_px) + step, step)) if w > tile_px else [0]
    ys = list(range(0, max(1, h - tile_px) + step, step)) if h > tile_px else [0]
    boxes = []
    for y in ys:
        for x in xs:
            x0 = min(x, max(0, w - tile_px))
            y0 = min(y, max(0, h - tile_px))
            boxes.append(BBox(x0, y0, min(w, x0 + tile_px), min(h, y0 + tile_px)))
    return list(dict.fromkeys(boxes))


def crop_with_context(img: Image.Image, box: BBox, context: float = 0.35, min_side: int = 224,
                      upscale_to: int = 448, max_side: int = 1024) -> Tuple[Image.Image, BBox]:
    """Crop ``box`` with surrounding context; enlarge tiny crops so the model sees detail.

    The box is first grown by ``context`` (fraction of its size) so relationships with the
    neighbourhood stay visible, then grown to at least ``min_side`` px, and finally the pixels are
    upscaled (Lanczos) so the shorter side reaches ``upscale_to`` (never above ``max_side``).
    Returns the crop and its box in original-image pixels.
    """
    w, h = img.size
    b = box.expand(context, w, h)
    if b.width < min_side or b.height < min_side:
        cx, cy = b.center
        hw, hh = max(b.width, min_side) / 2, max(b.height, min_side) / 2
        b = BBox(cx - hw, cy - hh, cx + hw, cy + hh).clamp(w, h)
    crop = img.crop((int(b.x0), int(b.y0), int(math.ceil(b.x1)), int(math.ceil(b.y1)))).convert("RGB")
    s = 1.0
    if min(crop.size) < upscale_to:
        s = upscale_to / float(min(crop.size))
    if max(crop.size) * s > max_side:
        s = max_side / float(max(crop.size))
    if abs(s - 1.0) > 1e-3:
        crop = crop.resize((max(1, round(crop.width * s)), max(1, round(crop.height * s))), Image.LANCZOS)
    return crop, b


def _dedupe(cands: List[Tuple[float, BBox, str, str]], iou_thr: float = 0.55) -> List[Tuple[float, BBox, str, str]]:
    keep: List[Tuple[float, BBox, str, str]] = []
    for c in sorted(cands, key=lambda t: -t[0]):
        if all(c[1].iou(k[1]) < iou_thr and c[1].intersection_over_self(k[1]) < 0.85 for k in keep):
            keep.append(c)
    return keep


def plan_views(img: Image.Image, *, global_side: int = 1024, hires_side: int = 1568, tile_px: int = 1024,
               use_tiles: bool = True, max_tiles: int = 2, max_regions: int = 4,
               detections: Optional[Sequence[Detection]] = None,
               ambiguity_boxes: Optional[Sequence[Tuple[BBox, str]]] = None,
               small_frac: float = 0.03, low_score: float = 0.3) -> List[View]:
    """Choose which views to inspect. Deterministic; never exceeds ``max_regions`` + ``max_tiles`` + 2 views."""
    w, h = img.size
    views: List[View] = [View("global", "global", BBox(0, 0, w, h), resized(img, global_side), "whole image", 1.0)]
    if max(w, h) > global_side * 1.15:
        views.append(View("hires", "hires", BBox(0, 0, w, h), resized(img, hires_side),
                          f"original is {w}x{h}; second pass at higher working resolution", 0.9))
    if use_tiles and max(w, h) > tile_px * 1.5:
        tiles = tile_boxes(w, h, tile_px)
        ranked = sorted(tiles, key=lambda t: -detail_score(img, t))[:max_tiles]
        for i, t in enumerate(ranked):
            crop = img.crop((int(t.x0), int(t.y0), int(t.x1), int(t.y1))).convert("RGB")
            views.append(View(f"tile{i}", "tile", t, crop, "information-dense tile of a large image",
                              0.6 - 0.05 * i))
    cands: List[Tuple[float, BBox, str, str]] = []
    for b, why in ambiguity_boxes or []:
        cands.append((1.0, b, f"ambiguous: {why}", why))
    area = float(w * h)
    for d in detections or []:
        frac = d.box.area / area
        if frac < small_frac:
            cands.append((0.7 + 0.2 * (1 - frac / small_frac) * 0.5, d.box, f"small object ({frac * 100:.1f}% of image)", d.label))
        elif d.score is not None and d.score < low_score:
            cands.append((0.6, d.box, "low detector score: needs a closer look", d.label))
    rid = 0
    for pr, b, why, lab in _dedupe(cands)[:max_regions]:
        crop, actual = crop_with_context(img, b)
        views.append(View(f"region{rid}", "region", actual, crop, why, pr, focus=b, label=lab))
        rid += 1
    return views
