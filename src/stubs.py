"""Deterministic TEST DOUBLES for the captioner and CLIP scorer.

!!! These are NOT models and produce NO scientific results. !!!

They exist so that the pipeline, the Streamlit app and the evaluation
plumbing can be exercised (in unit tests, CI, or on a machine that cannot
download model weights). Their "captions" are generated from simple pixel
statistics (brightness, dominant colour, texture), so enhancements can change
them in a plausible, reproducible way.  Never report numbers produced with
these classes as experimental findings.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Sequence

import cv2
import numpy as np
from PIL import Image

from .caption_generator import BaseCaptioner, CaptionResult
from .reliability_analyzer import LexicalEmbedder

STUB_NOTICE = "STUB BACKEND - deterministic test double, not a trained model"


def describe_pixels(image: Image.Image) -> str:
    arr = np.asarray(image.convert("RGB"))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    mean = float(gray.mean())
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    channel = int(np.argmax(arr.reshape(-1, 3).mean(axis=0)))
    colour = ["reddish", "greenish", "bluish"][channel]
    light = "dark" if mean < 70 else "bright" if mean > 150 else "evenly lit"
    texture = "smooth" if lap < 150 else "detailed" if lap < 1200 else "highly textured"
    return f"a {light} {colour} scene with {texture} surfaces"


class StubCaptioner(BaseCaptioner):
    name = "stub-captioner"

    def caption_batch(self, images: Sequence[Image.Image]) -> List[CaptionResult]:
        t0 = time.perf_counter()
        texts = [describe_pixels(im) for im in images]
        per_ms = (time.perf_counter() - t0) * 1000.0 / max(len(texts), 1)
        return [CaptionResult(t, self.name, per_ms) for t in texts]


class StubImageTextScorer:
    """Pseudo image-text similarity: hashed bag-of-words overlap with a pixel description."""

    def __init__(self) -> None:
        self._emb = LexicalEmbedder(dim=128)

    def embed_image(self, image: Image.Image) -> np.ndarray:
        return self._emb.embed([describe_pixels(image)])[0]

    def text_cosines(self, image_embedding: np.ndarray, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros(0)
        cos = self._emb.embed(list(texts)) @ image_embedding
        return 0.12 + 0.20 * np.clip(cos, 0.0, 1.0)   # mimic CLIP's typical 0.1-0.35 range


# --------------------------------------------------------------------------- #
# Scripted test doubles for the visual-understanding stack
# --------------------------------------------------------------------------- #
import re as _re
from typing import Any, Callable, Optional, Tuple, Union

from .grounding import Grounder
from .specialists import OCREngine, OCRLine, OCRResult
from .vision_models import VisionLanguageModel
from .vision_types import BBox, Detection, VLMResponse

Reply = Union[str, Callable[[Sequence[Image.Image], str], str]]


class ScriptedVLM(VisionLanguageModel):
    """A VLM test double that answers from a fixed script. ``simulated = True`` so every response, claim
    and ledger row derived from it is flagged as SIMULATED. It never looks at the pixels unless a rule
    callable does. Not a model; produces no scientific results."""
    provider = "scripted"
    simulated = True

    def __init__(self, model_id: str = "scripted-vlm", family: str = "scripted",
                 rules: Optional[Sequence[Tuple[str, Reply]]] = None, default: str = "unclear") -> None:
        self.model_id, self.family = model_id, family
        self.rules = [(_re.compile(p, _re.I | _re.S), r) for p, r in (rules or [])]
        self.default = default
        self.calls: List[Tuple[str, Tuple[int, int]]] = []
        self.call_options: List[Dict[str, Any]] = []

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature) -> VLMResponse:
        self.calls.append((prompt, images[0].size if images else (0, 0)))
        self.call_options.append({"prompt": prompt, "image_size": images[0].size if images else (0, 0),
                                  "max_tokens": max_tokens, "temperature": temperature,
                                  "json_mode": json_mode})
        text = self.default
        for pat, rep in self.rules:
            if pat.search(prompt):
                text = rep(images, prompt) if callable(rep) else rep
                break
        return VLMResponse(text, self.model_id, self.provider, 0.1, 10, 5, None, simulated=True, family=self.family)


class ScriptedGrounder(Grounder):
    """Returns fixed detections (``simulated=True``)."""
    name = "scripted-grounder"
    family = "detector:scripted"
    simulated = True

    def __init__(self, detections: Sequence[Detection]) -> None:
        self._dets = list(detections)

    def detect(self, image, queries=None, max_detections=50):
        return [Detection(d.label, d.box, d.score, d.source or self.name, True, d.family or self.family)
                for d in self._dets][:max_detections]


class ScriptedOCR(OCREngine):
    name = "scripted-ocr"
    family = "ocr"
    simulated = True

    def __init__(self, lines: Sequence[Tuple[str, Optional[BBox]]]) -> None:
        self._lines = list(lines)

    def read(self, image):
        return OCRResult([OCRLine(t, b, 0.9) for t, b in self._lines], self.name, self.family, True, True)
