"""Open-world handling: what to do about objects the fixed detector vocabulary (``GENERIC_VOCAB``, 70 words) cannot name.

Findings that motivated this module (code investigation, not measurements):

* The detector is queried only with ``GENERIC_VOCAB``. An object outside the list can never be *confirmed* by the detector
  (it stays "unverified" - the safe direction), and absence evidence is only emitted for words inside the vocabulary.
* CLIP evidence compared a claimed word against the *same* generic list. For an unusual word every alternative is unrelated, so the
  claimed word looked "specifically" supported whatever the image showed. That is a false-support risk: CLIP evidence is now
  withheld for out-of-vocabulary words (``clip_applicable``).
* Nothing looked for salient regions that no claim mentions.

What is implemented (all model-free except where a configured detector/verifier is used):

1. ``novel_terms``   - object words claimed by a caption that are not in the vocabulary -> dynamic detector queries.
   A detector asked for a specific word tends to confirm it, so such detections are labelled *prompted* (``+prompted`` in the
   source) and weighted lower; they only become strong support when an independent verifier names the region blind.
2. ``propose_regions`` - class-agnostic localisation with classical image processing (edges + colour contrast). Boxes are labelled
   ``UNIDENTIFIED`` - they never carry a class name.
3. ``unexplained`` - proposals not overlapping any detection or claim box. The pipeline asks the independent verifier (blind) to
   name at most a few; an unclear or conflicting answer leaves the region "unidentified" rather than forcing a label.

Limits: classical proposals are crude (texture/edge driven, they miss low-contrast objects and over-split textured ones); the
dynamic-query route and the proposal naming have only been exercised with scripted components and synthetic images here.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .text_matching import lemma
from .vision_types import BBox, Detection

UNIDENTIFIED = "unidentified object"
PROMPTED_TAG = "+prompted"
PROPOSAL_SOURCE = "proposal:opencv"
PROPOSAL_FAMILY = "detector:opencv-classical"


# --------------------------------------------------------------------------- #
# Vocabulary handling
# --------------------------------------------------------------------------- #
def in_vocab(term: str, vocab: Iterable[str]) -> bool:
    t = lemma(term.strip().lower())
    return any(t == lemma(v.strip().lower()) for v in vocab)


def novel_terms(object_values: Iterable[str], vocab: Iterable[str], limit: int = 6) -> List[str]:
    """Object words a caption claims that the fixed vocabulary cannot cover (order preserved, de-duplicated)."""
    vocab = list(vocab)
    out: List[str] = []
    for v in object_values:
        v = (v or "").strip().lower()
        if v and not in_vocab(v, vocab) and v not in out:
            out.append(v)
        if len(out) >= limit:
            break
    return out


def clip_applicable(term: str, vocab: Iterable[str]) -> bool:
    """CLIP z-scores against the generic list are only meaningful for words that belong to that list's neighbourhood."""
    return in_vocab(term, vocab)


def is_prompted(d: Detection) -> bool:
    return PROMPTED_TAG in (d.source or "")


def mark_prompted(dets: Sequence[Detection]) -> List[Detection]:
    return [Detection(d.label, d.box, d.score, (d.source or "detector") + PROMPTED_TAG, d.simulated, d.family) for d in dets]


# --------------------------------------------------------------------------- #
# Class-agnostic proposals (classical)
# --------------------------------------------------------------------------- #
def _inter(a: BBox, b: BBox) -> float:
    return max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))


def _iou(a: BBox, b: BBox) -> float:
    inter = _inter(a, b)
    ua = a.area + b.area - inter
    return inter / ua if ua > 0 else 0.0


def propose_regions(image: Image.Image, max_regions: int = 8, min_frac: float = 0.01, max_frac: float = 0.6,
                    work_side: int = 320) -> List[Detection]:
    """Salient-region proposals without any class label. ``score`` is an objectness proxy in [0,1] (edge density x contrast), NOT a probability."""
    rgb = np.asarray(image.convert("RGB"))
    h0, w0 = rgb.shape[:2]
    s = work_side / max(h0, w0) if max(h0, w0) > work_side else 1.0
    small = cv2.resize(rgb, (max(8, int(w0 * s)), max(8, int(h0 * s))), interpolation=cv2.INTER_AREA) if s != 1.0 else rgb
    h, w = small.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_RGB2LAB).astype(np.float32)
    # colour distance of every pixel from the median border colour (the usual background) + gradient magnitude
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]], axis=0)
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    grad = cv2.magnitude(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    sal = dist / (dist.max() + 1e-6) * 0.7 + grad / (grad.max() + 1e-6) * 0.3
    thr, _ = cv2.threshold((sal * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = (sal * 255 > max(thr, 40)).astype(np.uint8) * 255
    k = max(3, int(0.02 * max(h, w)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cands: List[Tuple[float, BBox]] = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        frac = (bw * bh) / float(w * h)
        if frac < min_frac or frac > max_frac or area < 0.35 * bw * bh * 0.5:
            continue
        region = sal[y:y + bh, x:x + bw]
        score = float(np.clip(region.mean() * 1.5, 0.0, 1.0))
        cands.append((score, BBox(float(x) / s, float(y) / s, float(x + bw) / s, float(y + bh) / s).clamp(w0, h0)))
    cands.sort(key=lambda t: -t[0])
    kept: List[Detection] = []
    for score, box in cands:
        if all(_iou(box, d.box) < 0.5 for d in kept):
            kept.append(Detection(UNIDENTIFIED, box, round(score, 3), PROPOSAL_SOURCE, False, PROPOSAL_FAMILY))
        if len(kept) >= max_regions:
            break
    return kept


def unexplained(proposals: Sequence[Detection], known: Sequence[BBox], iou_thr: float = 0.3, cover_thr: float = 0.6) -> List[Detection]:
    """Proposals that no known box (detections / claim regions) accounts for."""
    out = []
    for p in proposals:
        covered = False
        for b in known:
            if _iou(p.box, b) >= iou_thr or _inter(p.box, b) / max(1e-6, p.box.area) >= cover_thr:
                covered = True
                break
        if not covered:
            out.append(p)
    return out


def describe_regions(regions: Sequence[Detection], names: Dict[int, str]) -> List[Dict[str, object]]:
    """JSON-ready summary. ``names`` maps region index -> a blind verifier's answer (absent / 'unclear' => stays unidentified)."""
    out = []
    for i, r in enumerate(regions):
        nm = (names.get(i) or "").strip()
        unclear = (not nm) or nm.lower().startswith(("unclear", "unknown", "i cannot", "i can't", "not sure"))
        out.append({"box": r.box.to_list(), "objectness_proxy": r.score, "label": UNIDENTIFIED,
                    "verifier_name": None if unclear else nm,
                    "status": "named by one independent verifier (unconfirmed)" if not unclear else "unidentified"})
    return out
