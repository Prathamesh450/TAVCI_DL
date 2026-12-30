"""Adaptive, explainable caption selection.

Turns the per-candidate evidence (:class:`~src.reliability_analyzer.CandidateSignals`)
into an *estimated reliability score* and decides whether to

1. adopt an enhanced-image caption (only if the evidence beats the original by a margin),
2. retain the original-image caption (default / fall-back), and/or
3. flag the case as uncertain.

The estimated reliability score is a weighted combination of heuristic signals.
It is **not** a probability of correctness. The selector is a pure function of
the cached signals, so thresholds can be tuned without re-running any model.

    R_i = ( w_clip*A_i + w_agree*C_i + w_stab*(1 - S_i) + w_qual*(1 - Q_i) ) / sum(w)

    A_i  CLIP alignment of caption i with the ORIGINAL image, clip(w*cos, 0, 1)
    C_i  consensus with the other candidate captions
    S_i  enhancement sensitivity (caption change relative to the original caption)
    Q_i  enhancement severity (pixel-level change)

The original candidate has S = Q = 0 by definition, which acts as a prior in
favour of the unmodified image; an enhanced caption must overcome it by
``switch_margin``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from config import CANDIDATE_LABELS, CANDIDATE_ORDER, SelectorConfig
from .reliability_analyzer import CandidateSignals, _norm_text


def label_of(key: str) -> str:
    return CANDIDATE_LABELS.get(key, key)


@dataclass
class ScoreBreakdown:
    key: str
    total: float
    alignment: Optional[float]      # A_i in [0, 1] (None when CLIP evidence is unavailable)
    agreement: float
    stability: float                # 1 - sensitivity
    quality: float                  # 1 - severity
    parts: Dict[str, float] = field(default_factory=dict)  # weighted contributions


@dataclass
class SelectionResult:
    selected_key: str
    selected_caption: str
    status: str                                  # original_retained | enhanced_selected | secondary_selected
    uncertain: bool
    uncertainty_reasons: List[str]
    harmful: Dict[str, List[str]]                # key -> reasons it was judged potentially harmful
    scores: Dict[str, ScoreBreakdown]
    explanation: List[str]
    rejected: Dict[str, str]                     # key -> why it was not selected
    clip_available: bool = True

    def to_dict(self) -> dict:
        return {
            "selected_key": self.selected_key, "selected_caption": self.selected_caption,
            "status": self.status, "uncertain": self.uncertain,
            "uncertainty_reasons": self.uncertainty_reasons, "harmful": self.harmful,
            "scores": {k: {"total": v.total, "alignment": v.alignment, "agreement": v.agreement,
                           "stability": v.stability, "quality": v.quality, "parts": v.parts}
                       for k, v in self.scores.items()},
            "explanation": self.explanation, "rejected": self.rejected,
            "clip_available": self.clip_available,
        }


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


class AdaptiveCaptionSelector:
    def __init__(self, config: Optional[SelectorConfig] = None) -> None:
        self.cfg = config or SelectorConfig()

    # ------------------------------------------------------------------ #
    def alignment(self, sig: CandidateSignals) -> Optional[float]:
        """CLIPScore-style rescaling of the cosine (Hessel et al., 2021)."""
        if self.cfg.ignore_clip or sig.clip_cosine is None:
            return None
        return _clip01(self.cfg.clip_rescale_w * sig.clip_cosine)

    def score(self, sig: CandidateSignals) -> ScoreBreakdown:
        c = self.cfg
        a = self.alignment(sig)
        weights = {"alignment": c.w_clip if a is not None else 0.0,
                   "agreement": c.w_agreement,
                   "stability": c.w_stability,
                   "quality": c.w_quality}
        total_w = sum(weights.values())
        if total_w <= 0:
            raise ValueError("At least one reliability weight must be positive.")
        values = {"alignment": a if a is not None else 0.0,
                  "agreement": _clip01(sig.agreement),
                  "stability": _clip01(1.0 - sig.sensitivity),
                  "quality": _clip01(1.0 - sig.severity)}
        parts = {k: weights[k] * values[k] / total_w for k in weights}
        return ScoreBreakdown(key=sig.key, total=float(sum(parts.values())), alignment=a,
                              agreement=values["agreement"], stability=values["stability"],
                              quality=values["quality"], parts=parts)

    # ------------------------------------------------------------------ #
    def _harm_reasons(self, sig: CandidateSignals, sb: ScoreBreakdown,
                      orig: ScoreBreakdown) -> List[str]:
        c, reasons = self.cfg, []
        if not c.enable_harm_check or sb.alignment is None or orig.alignment is None:
            return reasons
        drop = orig.alignment - sb.alignment
        if sig.sensitivity > c.harm_sensitivity and drop > c.harm_clip_drop:
            reasons.append(
                f"caption changed strongly (sensitivity {sig.sensitivity:.2f} > {c.harm_sensitivity:.2f}) "
                f"and aligns worse with the original image (alignment {sb.alignment:.2f} vs "
                f"{orig.alignment:.2f})")
        if sig.reference_support_mean is not None and sig.added_word_support:
            weak = sorted(w for w, s in sig.added_word_support.items()
                          if s < sig.reference_support_mean - c.unsupported_margin)
            if weak and sb.alignment <= orig.alignment:
                reasons.append("introduces weakly supported word(s) not in the original caption: "
                               + ", ".join(weak) + " (heuristic CLIP check)")
        return reasons

    # ------------------------------------------------------------------ #
    def select(self, signals: Mapping[str, CandidateSignals]) -> SelectionResult:
        c = self.cfg
        if "original" not in signals:
            raise KeyError("signals must contain the 'original' candidate")
        keys = [k for k in CANDIDATE_ORDER if k in signals] + \
               [k for k in signals if k not in CANDIDATE_ORDER]
        scores = {k: self.score(signals[k]) for k in keys}
        orig = scores["original"]
        clip_ok = orig.alignment is not None

        harmful: Dict[str, List[str]] = {}
        for k in keys:
            if k == "original":
                continue
            r = self._harm_reasons(signals[k], scores[k], orig)
            if r:
                harmful[k] = r

        eligible = [k for k in keys if k != "original" and k not in harmful]
        best_key: Optional[str] = None
        if eligible:  # ties resolve to the earliest candidate in CANDIDATE_ORDER
            best_key = max(eligible, key=lambda k: (round(scores[k].total, 12), -keys.index(k)))

        selected = "original"
        # Strict inequality: an exact tie (e.g. margin 0 and equal scores) keeps the
        # original image's caption, which is the conservative default.
        if best_key is not None and scores[best_key].total > orig.total + c.switch_margin + 1e-12:
            selected = best_key

        # ---- uncertainty ------------------------------------------------- #
        reasons: List[str] = []
        sel_sb = scores[selected]
        if not clip_ok:
            reasons.append("CLIP evidence unavailable; reliability rests on caption agreement only")
        elif sel_sb.alignment is not None and sel_sb.alignment < c.min_alignment:
            reasons.append(f"low image-text alignment ({sel_sb.alignment:.2f} < {c.min_alignment:.2f})")
        if sel_sb.agreement < c.min_agreement:
            reasons.append(f"candidate captions disagree (agreement {sel_sb.agreement:.2f} < "
                           f"{c.min_agreement:.2f})")
        ranked = sorted([k for k in keys if k not in harmful], key=lambda k: -scores[k].total)
        if len(ranked) >= 2:
            top, runner = ranked[0], ranked[1]
            if (scores[top].total - scores[runner].total < c.uncertainty_gap
                    and _norm_text(signals[top].caption) != _norm_text(signals[runner].caption)):
                reasons.append(
                    f"close call between differing captions "
                    f"({label_of(top)} vs {label_of(runner)}, score gap "
                    f"{scores[top].total - scores[runner].total:.3f} < {c.uncertainty_gap:.3f})")
        uncertain = bool(reasons)

        # ---- explanation ------------------------------------------------- #
        expl: List[str] = []
        sel_sig = signals[selected]
        if selected == "original":
            if best_key is None and not harmful:
                expl.append("Original caption retained: no enhanced candidate available.")
            else:
                expl.append("Original-image caption retained: no enhanced caption exceeded the original's "
                            f"estimated reliability by the required margin ({c.switch_margin:.2f}).")
        else:
            expl.append(
                f"{label_of(selected)} caption selected: its estimated reliability "
                f"{sel_sb.total:.3f} exceeds the original's {orig.total:.3f} by "
                f"{sel_sb.total - orig.total:+.3f} (required margin {c.switch_margin:.2f}).")
            if sel_sb.alignment is not None and orig.alignment is not None:
                expl.append(f"Its CLIP alignment with the original image is {sel_sb.alignment:.2f} "
                            f"vs {orig.alignment:.2f} for the original caption.")

        rejected: Dict[str, str] = {}
        for k in keys:
            if k == selected:
                continue
            sg, sb = signals[k], scores[k]
            if k in harmful:
                why = "flagged as potentially harmful: " + "; ".join(harmful[k])
            elif _norm_text(sg.caption) == _norm_text(sel_sig.caption):
                why = "identical wording to the selected caption (no independent evidence)"
            elif selected == "original":
                why = (f"estimated reliability {sb.total:.3f} does not exceed the original's "
                       f"{orig.total:.3f} by the required margin {c.switch_margin:.2f}")
            else:
                why = (f"estimated reliability {sb.total:.3f} is lower than the selected "
                       f"{label_of(selected)} caption ({sel_sb.total:.3f})")
            rejected[k] = why
            expl.append(f"Rejected {label_of(k)}: {why}.")

        if harmful:
            expl.append("Potentially harmful enhancement(s): " +
                        ", ".join(label_of(k) for k in harmful) + ".")
        if uncertain:
            expl.append("Uncertainty warning: " + "; ".join(reasons) + ".")

        status = ("original_retained" if selected == "original" else
                  "secondary_selected" if selected == "secondary" else "enhanced_selected")
        return SelectionResult(
            selected_key=selected, selected_caption=sel_sig.caption, status=status,
            uncertain=uncertain, uncertainty_reasons=reasons, harmful=harmful, scores=scores,
            explanation=expl, rejected=rejected, clip_available=clip_ok)
