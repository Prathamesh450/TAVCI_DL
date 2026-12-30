"""Routing: which task is this, how much effort to spend, when to escalate, and when to abstain.

Nothing here is learned from data unless you fit it. The defaults are transparent rules; the
:class:`ConfidenceCalibrator` is the only component that turns scores into *calibrated* numbers, and it
refuses to emit a probability until it has been fitted on labelled claims (``predict`` returns ``None``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

from .multiscale import visual_complexity
from .toolbox import Toolbox
from .vision_models import extract_json
from .vision_types import BudgetExceeded, VLMError, short

# --------------------------------------------------------------------------- #
# Modes
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModeBudget:
    name: str
    max_calls: int
    max_regions: int
    max_tiles: int
    ground: bool                  # run a detector / grounding model
    verify_claims: bool           # evidence-based claim verification
    specialists: bool             # chart / diagram / table / OCR specialists
    enhancement_candidates: str   # "never" | "when_degraded" | "always"
    second_opinion: bool          # ask a second, independent model for an alternative description
    description: str = ""


MODES: Dict[str, ModeBudget] = {
    "fast": ModeBudget("fast", 4, 0, 0, False, True, False, "never", False,
                       "one generation + a few model-free checks and one independent global probe; no crops"),
    "balanced": ModeBudget("balanced", 16, 3, 1, True, True, True, "when_degraded", False,
                           "grounding, a few context crops, claim verification, specialists when the task needs them"),
    "deep": ModeBudget("deep", 48, 6, 4, True, True, True, "always", True,
                       "tiles and many crops, second opinion, enhancement candidates verified against the original"),
}


def get_mode(name: str) -> ModeBudget:
    if name not in MODES:
        raise ValueError(f"unknown mode {name!r}; choose from {sorted(MODES)}")
    return MODES[name]


# --------------------------------------------------------------------------- #
# Task routing
# --------------------------------------------------------------------------- #
TASK_CATEGORIES = ("photo", "document", "chart", "diagram", "table", "screenshot", "artwork", "other")
CLASSIFY_PROMPT = ("Which one word best describes the TYPE of this image? Choose exactly one of: "
                   "photo, document, chart, diagram, table, screenshot, artwork, other. Answer with that one word only.")

SPECIALIST_FOR = {"chart": "chart", "diagram": "diagram", "table": "table", "document": "ocr", "screenshot": "ocr"}


@dataclass
class TaskRoute:
    category: str
    source: str                   # "model" | "heuristic" | "user"
    confidence: str               # "low" | "medium" | "high": qualitative, not a probability
    specialist: Optional[str]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def image_statistics(img: Image.Image) -> Dict[str, float]:
    a = np.asarray(img.convert("RGB").resize((256, 256)))
    g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    q = (a // 32).reshape(-1, 3)
    n_colours = len({tuple(x) for x in q[:: 4]})
    edges = cv2.Canny(g, 80, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 60, minLineLength=60, maxLineGap=4)
    axis_lines = 0
    if lines is not None:
        for l in np.asarray(lines).reshape(-1, 4):
            dx, dy = abs(l[2] - l[0]), abs(l[3] - l[1])
            axis_lines += int(min(dx, dy) <= 2)
    return {"white_frac": float(np.mean(g > 235)), "n_colours": float(n_colours), "edge_density": float(np.mean(edges > 0)),
            "axis_lines": float(axis_lines), "complexity": visual_complexity(img)}


def heuristic_category(img: Image.Image) -> TaskRoute:
    """Cheap, model-free guess. It can only tell graphics-on-white from photographs; it does not pretend to
    distinguish a chart from a table - that needs a model or the user."""
    s = image_statistics(img)
    if s["white_frac"] > 0.55 and s["n_colours"] < 60:
        return TaskRoute("document", "heuristic", "low", "ocr",
                         f"mostly white ({s['white_frac']:.0%}) with few colours and {int(s['axis_lines'])} axis-aligned lines: "
                         "document-like (chart/table/diagram cannot be told apart without a model)")
    return TaskRoute("photo", "heuristic", "low", None, "natural-image statistics (many colours, little flat white)")


def route_task(img: Image.Image, toolbox: Optional[Toolbox] = None, user_hint: Optional[str] = None) -> TaskRoute:
    if user_hint:
        h = user_hint.lower().strip()
        if h in TASK_CATEGORIES:
            return TaskRoute(h, "user", "high", SPECIALIST_FOR.get(h), "category chosen by the user")
    base = heuristic_category(img)
    if toolbox is None or toolbox.usage is None:
        return base
    model = toolbox.light or toolbox.generator
    try:
        resp = toolbox.call(model, [img], CLASSIFY_PROMPT, stage="task_routing", max_tokens=8, temperature=0.0, purpose="classify")
    except (VLMError, BudgetExceeded) as e:
        toolbox.notes.append(f"task routing fell back to heuristics: {short(str(e), 100)}")
        return base
    word = (resp.text.strip().lower().split() or [""])[0].strip(".,:;\"'")
    if word in TASK_CATEGORIES:
        return TaskRoute(word, "model", "medium", SPECIALIST_FOR.get(word), f"classified by {model.model_id}")
    return base


# --------------------------------------------------------------------------- #
# Calibration (isotonic regression via pool-adjacent-violators; no sklearn needed)
# --------------------------------------------------------------------------- #
def pav(y: Sequence[float], w: Optional[Sequence[float]] = None) -> List[float]:
    """Pool Adjacent Violators: the non-decreasing sequence closest to ``y`` in weighted least squares."""
    vals = [[float(v), float(wi), 1] for v, wi in zip(y, w if w is not None else [1.0] * len(y))]
    out: List[List[float]] = []
    for v in vals:
        out.append(v)
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            b, a = out.pop(), out.pop()
            tw = a[1] + b[1]
            out.append([(a[0] * a[1] + b[0] * b[1]) / tw, tw, a[2] + b[2]])
    res: List[float] = []
    for v, _, n in out:
        res.extend([v] * int(n))
    return res


def expected_calibration_error(p: Sequence[float], y: Sequence[int], bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    if len(p) == 0:
        return float("nan")
    idx = np.minimum((p * bins).astype(int), bins - 1)
    ece = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


class ConfidenceCalibrator:
    """Maps an uncalibrated evidence score to an empirical frequency of 'claim was correct'.

    ``predict`` returns ``None`` until :meth:`fit` has seen enough labelled data (``min_samples``), because
    a score that has not been calibrated is not a probability and must not be presented as one.
    """

    def __init__(self, min_samples: int = 50) -> None:
        self.min_samples = min_samples
        self.xs: List[float] = []
        self.ys: List[float] = []
        self.n_fit = 0

    @property
    def fitted(self) -> bool:
        return self.n_fit >= self.min_samples and bool(self.xs)

    def fit(self, scores: Sequence[float], correct: Sequence[int]) -> "ConfidenceCalibrator":
        order = np.argsort(scores, kind="stable")
        s = np.asarray(scores, float)[order]
        y = np.asarray(correct, float)[order]
        self.n_fit = len(s)
        if len(s) == 0:
            self.xs, self.ys = [], []
            return self
        fit = pav(y)
        self.xs, self.ys = s.tolist(), fit
        return self

    def predict(self, score: float) -> Optional[float]:
        if not self.fitted:
            return None
        return float(np.interp(score, self.xs, self.ys))

    def ece(self, scores: Sequence[float], correct: Sequence[int], bins: int = 10) -> float:
        preds = [self.predict(s) for s in scores]
        if any(p is None for p in preds):
            return float("nan")
        return expected_calibration_error(preds, correct, bins)

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump({"xs": self.xs, "ys": self.ys, "n_fit": self.n_fit, "min_samples": self.min_samples}, f)

    @classmethod
    def load(cls, path: str) -> "ConfidenceCalibrator":
        d = json.load(open(path))
        c = cls(d.get("min_samples", 50))
        c.xs, c.ys, c.n_fit = d["xs"], d["ys"], d["n_fit"]
        return c


# --------------------------------------------------------------------------- #
# Escalation / abstention
# --------------------------------------------------------------------------- #
@dataclass
class RouteDecision:
    action: str                       # accept | escalate | abstain
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"action": self.action, "reasons": self.reasons}


@dataclass
class AnalysisSignals:
    n_claims: int
    n_supported: int
    n_unsupported: int
    n_unsupported_important: int
    n_unverified: int
    generator_verifier_disagreement: Optional[float] = None   # fraction of claims the independent verifier contradicts
    complexity: float = 0.0
    megapixels: float = 0.0
    calls_left: Optional[int] = None
    mode: str = "balanced"


def decide_next(sig: AnalysisSignals, *, min_verified_fraction: float = 0.3) -> RouteDecision:
    """Accept the analysis, spend more effort on it, or abstain from detailed claims.

    Rules (all explicit, none learned):
    * Abstain when too few claims could be checked at all, and no budget is left to check more.
    * Escalate when important claims are contradicted, the verifiers disagree, or the image is large/complex
      and the current mode is not 'deep', provided budget remains.
    * Otherwise accept.
    """
    reasons: List[str] = []
    n = max(sig.n_claims, 1)
    verified_frac = 1.0 - sig.n_unverified / n
    can_spend = sig.mode != "deep" and (sig.calls_left is None or sig.calls_left > 2)
    if sig.n_unsupported_important:
        reasons.append(f"{sig.n_unsupported_important} important claim(s) contradicted by independent evidence")
    if sig.generator_verifier_disagreement is not None and sig.generator_verifier_disagreement > 0.25:
        reasons.append(f"independent verifier disagrees with {sig.generator_verifier_disagreement:.0%} of claims")
    if sig.complexity > 0.6 or sig.megapixels > 4.0:
        reasons.append("high visual complexity / resolution: fine detail may be missed at the working resolution")
    if reasons and can_spend:
        return RouteDecision("escalate", reasons)
    if verified_frac < min_verified_fraction:
        return RouteDecision("abstain", [f"only {verified_frac:.0%} of claims could be checked against independent evidence"] + reasons)
    return RouteDecision("accept", reasons)
