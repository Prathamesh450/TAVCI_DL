"""Central pipeline: enhance -> caption -> analyse reliability -> select.

The expensive, model-dependent stages (captioning, CLIP) are separated from
the cheap decision stage so that selection thresholds can be re-evaluated on
cached signals (:meth:`CaptioningPipeline.reselect`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from config import (CANDIDATE_ORDER, AppConfig, EnhancementParams, SelectorConfig)
from .caption_generator import BaseCaptioner, ModelLoadError
from .caption_selector import AdaptiveCaptionSelector, SelectionResult
from .image_enhancement import (EnhancementResult, ImageSource, apply_enhancements, array_to_pil,
                                load_image, pil_to_rgb_array)
from .image_quality import QualityMetrics, compute_quality, enhancement_severity
from .reliability_analyzer import (CandidateSignals, ImageTextScorer, ReliabilityAnalyzer,
                                   TextEmbedder)


@dataclass
class CandidateSet:
    """Original + enhanced images with their captions and image-quality data."""
    images: Dict[str, np.ndarray]
    captions: Dict[str, str]
    enhancement: Dict[str, EnhancementResult]
    quality: Dict[str, QualityMetrics]
    severity: Dict[str, float]
    caption_time_ms: Dict[str, float]
    enhancement_time_ms: Dict[str, float]


@dataclass
class PipelineResult:
    original_size: tuple
    working_size: tuple
    candidates: CandidateSet
    signals: Dict[str, CandidateSignals]
    selection: SelectionResult
    secondary_caption: Optional[str] = None
    secondary_error: Optional[str] = None
    timings_ms: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """JSON-safe summary (images are not included)."""
        cands = {}
        for k, cap in self.candidates.captions.items():
            enh = self.candidates.enhancement.get(k)
            cands[k] = {
                "caption": cap,
                "method": enh.method if enh else None,
                "params": enh.params if enh else None,
                "quality": self.candidates.quality[k].to_dict() if k in self.candidates.quality else None,
                "severity": self.candidates.severity.get(k, 0.0),
                "enhancement_time_ms": self.candidates.enhancement_time_ms.get(k, 0.0),
                "caption_time_ms": self.candidates.caption_time_ms.get(k, 0.0),
            }
        return {
            "original_size": list(self.original_size), "working_size": list(self.working_size),
            "candidates": cands,
            "signals": {k: s.to_dict() for k, s in self.signals.items()},
            "selection": self.selection.to_dict(),
            "secondary_caption": self.secondary_caption, "secondary_error": self.secondary_error,
            "timings_ms": self.timings_ms,
        }


class CaptioningPipeline:
    def __init__(self, captioner: BaseCaptioner,
                 scorer: Optional[ImageTextScorer] = None,
                 embedder: Optional[TextEmbedder] = None,
                 secondary_captioner: Optional[BaseCaptioner] = None,
                 config: Optional[AppConfig] = None) -> None:
        self.captioner = captioner
        self.secondary = secondary_captioner
        self.config = config or AppConfig()
        self.analyzer = ReliabilityAnalyzer(scorer=scorer, embedder=embedder)

    # -- stage 1: enhancement + captioning + quality ------------------------ #
    def prepare(self, image: Image.Image,
                params: Optional[EnhancementParams] = None) -> CandidateSet:
        rgb = pil_to_rgb_array(image)
        enhanced = apply_enhancements(rgb, params or self.config.enhancement)

        images: Dict[str, np.ndarray] = {"original": rgb}
        images.update({k: v.image for k, v in enhanced.items()})
        order = [k for k in CANDIDATE_ORDER if k in images]

        quality = {k: compute_quality(images[k]) for k in order}
        severity = {k: (0.0 if k == "original" else enhancement_severity(rgb, images[k])) for k in order}

        results = self.captioner.caption_batch([array_to_pil(images[k]) for k in order])
        captions = {k: r.text for k, r in zip(order, results)}
        cap_ms = {k: r.time_ms for k, r in zip(order, results)}
        enh_ms = {k: (enhanced[k].time_ms if k in enhanced else 0.0) for k in order}
        return CandidateSet(images, captions, enhanced, quality, severity, cap_ms, enh_ms)

    # -- stage 2: reliability signals -------------------------------------- #
    def analyze(self, original: Image.Image, cs: CandidateSet,
                extra_captions: Optional[Dict[str, str]] = None) -> Dict[str, CandidateSignals]:
        captions = dict(cs.captions)
        severity, quality = dict(cs.severity), {k: v.to_dict() for k, v in cs.quality.items()}
        enh_ms, cap_ms = dict(cs.enhancement_time_ms), dict(cs.caption_time_ms)
        for k, text in (extra_captions or {}).items():
            captions[k] = text
            severity[k] = 0.0                       # secondary model sees the unmodified image
            quality[k] = quality["original"]
            enh_ms[k] = 0.0
        return self.analyzer.analyze(original, captions, severity=severity, quality=quality,
                                     enhancement_time_ms=enh_ms, caption_time_ms=cap_ms)

    # -- stage 3: decision --------------------------------------------------- #
    @staticmethod
    def reselect(signals: Dict[str, CandidateSignals],
                 selector_config: Optional[SelectorConfig] = None) -> SelectionResult:
        """Run only the (cheap) decision stage on already computed signals."""
        return AdaptiveCaptionSelector(selector_config).select(signals)

    # -- everything ----------------------------------------------------------- #
    def run(self, source: ImageSource, params: Optional[EnhancementParams] = None,
            selector_config: Optional[SelectorConfig] = None) -> PipelineResult:
        sel_cfg = selector_config or self.config.selector
        t_total = time.perf_counter()
        full = load_image(source)
        original_size = full.size
        work = load_image(full, max_side=self.config.caption.max_image_side)

        t0 = time.perf_counter()
        cs = self.prepare(work, params)
        prep_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        signals = self.analyze(work, cs)
        analysis_ms = (time.perf_counter() - t0) * 1000.0
        selection = self.reselect(signals, sel_cfg)

        secondary_caption = secondary_error = None
        if selection.uncertain and sel_cfg.use_secondary_on_uncertain and self.secondary is not None:
            try:
                secondary_caption = self.secondary.caption(work).text
                signals = self.analyze(work, cs, extra_captions={"secondary": secondary_caption})
                selection = self.reselect(signals, sel_cfg)
            except ModelLoadError as exc:
                secondary_error = str(exc)  # optional model unavailable: keep the first decision
            except Exception as exc:        # never let the optional path crash the pipeline
                secondary_error = f"secondary captioner failed: {exc}"

        timings = {
            "enhancement_ms": float(sum(cs.enhancement_time_ms.values())),
            "captioning_ms": float(sum(cs.caption_time_ms.values())),
            "prepare_total_ms": prep_ms, "reliability_analysis_ms": analysis_ms,
            "total_ms": (time.perf_counter() - t_total) * 1000.0,
        }
        return PipelineResult(original_size, work.size, cs, signals, selection,
                              secondary_caption, secondary_error, timings)
