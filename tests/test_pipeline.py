"""End-to-end pipeline behaviour using deterministic test doubles (no model downloads)."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import List, Sequence

import numpy as np
import pytest
from PIL import Image

from config import AppConfig, SelectorConfig
from src.caption_generator import (BaseCaptioner, BlipCaptioner, CaptionResult, ModelLoadError,
                                   get_captioner)
from src.image_enhancement import ImageLoadError
from src.pipeline import CaptioningPipeline
from src.stubs import StubCaptioner, StubImageTextScorer
from tests.conftest import FakeScorer


class FixedCaptioner(BaseCaptioner):
    """Returns a preset caption per call order (original, denoised, ...)."""
    name = "fixed"

    def __init__(self, captions: Sequence[str]) -> None:
        self.captions = list(captions)

    def caption_batch(self, images) -> List[CaptionResult]:
        return [CaptionResult(self.captions[i % len(self.captions)], self.name, 1.0) for i in range(len(images))]


class BrokenCaptioner(BaseCaptioner):
    name = "broken"

    def caption_batch(self, images):
        raise ModelLoadError("weights unavailable")


@pytest.fixture
def pipe() -> CaptioningPipeline:
    return CaptioningPipeline(StubCaptioner(), StubImageTextScorer())


def test_full_run_produces_all_artifacts(pipe, pil_scene):
    res = pipe.run(pil_scene)
    assert list(res.candidates.captions) == ["original", "denoised", "sharpened", "brightness_contrast", "gamma"]
    assert set(res.signals) == set(res.candidates.captions)
    assert res.selection.selected_key in res.signals
    assert res.selection.selected_caption == res.signals[res.selection.selected_key].caption
    assert res.selection.explanation
    for k in ("enhancement_ms", "captioning_ms", "reliability_analysis_ms", "total_ms"):
        assert res.timings_ms[k] >= 0
    json.dumps(res.to_dict())  # fully JSON-serialisable (no images, no numpy scalars)


def test_original_image_is_not_modified(pipe, noisy_rgb, tmp_path):
    p = tmp_path / "in.png"
    Image.fromarray(noisy_rgb).save(p)
    raw = p.read_bytes()
    res = pipe.run(p)
    assert p.read_bytes() == raw, "input file changed"
    assert np.array_equal(res.candidates.images["original"], noisy_rgb)


def test_working_copy_is_downscaled_but_reports_original_size(noisy_rgb):
    cfg = AppConfig()
    cfg.caption.max_image_side = 100
    res = CaptioningPipeline(StubCaptioner(), StubImageTextScorer(), config=cfg).run(Image.fromarray(noisy_rgb))
    assert res.original_size == (240, 180) and max(res.working_size) == 100


def test_reselect_matches_run_and_responds_to_config(pipe, pil_scene):
    res = pipe.run(pil_scene)
    again = pipe.reselect(res.signals, pipe.config.selector)
    assert again.selected_key == res.selection.selected_key
    never = pipe.reselect(res.signals, replace(pipe.config.selector, switch_margin=1.0))
    assert never.selected_key == "original"


def test_runs_without_clip_and_flags_uncertainty(pil_scene):
    res = CaptioningPipeline(StubCaptioner(), scorer=None).run(pil_scene)
    assert not res.selection.clip_available and res.selection.uncertain
    assert all(s.clip_cosine is None for s in res.signals.values())


def test_selects_enhanced_caption_when_it_is_better_aligned(pil_scene):
    # Several enhancements recover the same, far better aligned caption; the original is poor.
    # (A lone outlier would be out-voted by the consensus signal - that is by design.)
    caps = ["a blob", "a dog runs on grass", "a dog runs on grass", "a blob", "a dog runs on grass"]
    scorer = FakeScorer({"dog": 0.33, "blob": 0.14})
    res = CaptioningPipeline(FixedCaptioner(caps), scorer).run(pil_scene)
    assert res.selection.status == "enhanced_selected"
    assert res.selection.selected_caption == "a dog runs on grass"
    assert res.selection.selected_key in {"denoised", "sharpened", "gamma"}


def test_lone_outlier_is_outvoted_by_consensus(pil_scene):
    """Documented trade-off: one divergent enhanced caption does not override the majority."""
    caps = ["a blob", "a dog runs on grass", "a blob", "a blob", "a blob"]
    res = CaptioningPipeline(FixedCaptioner(caps), FakeScorer({"dog": 0.33, "blob": 0.14})).run(pil_scene)
    assert res.selection.selected_key == "original"
    # ...but it can be made to win by weighting CLIP evidence more heavily
    cfg = SelectorConfig(w_clip=1.0, w_agreement=0.0, w_stability=0.0, w_quality=0.0)
    res2 = CaptioningPipeline(FixedCaptioner(caps), FakeScorer({"dog": 0.33, "blob": 0.14})
                              ).run(pil_scene, selector_config=cfg)
    assert res2.selection.selected_key == "denoised"


def test_falls_back_to_original_when_enhancement_hurts(pil_scene):
    caps = ["a dog runs on grass", "a cat on a sofa", "a dog runs on grass", "a dog runs on grass", "a dog runs on grass"]
    scorer = FakeScorer({"dog": 0.32, "cat": 0.18, "sofa": 0.18})
    res = CaptioningPipeline(FixedCaptioner(caps), scorer).run(pil_scene)
    assert res.selection.selected_key == "original" and "denoised" in res.selection.harmful


def test_model_failure_surfaces_as_model_load_error(pil_scene):
    with pytest.raises(ModelLoadError):
        CaptioningPipeline(BrokenCaptioner(), None).run(pil_scene)


def test_bad_inputs_raise_image_load_error(pipe, tmp_path):
    with pytest.raises(ImageLoadError):
        pipe.run(tmp_path / "nope.jpg")
    with pytest.raises(ImageLoadError):
        pipe.run(b"garbage")


def _uncertain_cfg() -> SelectorConfig:
    return SelectorConfig(min_alignment=1.1, use_secondary_on_uncertain=True)  # forces "uncertain"


def test_secondary_model_is_used_only_for_uncertain_cases(pil_scene):
    secondary = FixedCaptioner(["a dog on a lawn"])
    p = CaptioningPipeline(StubCaptioner(), StubImageTextScorer(), secondary_captioner=secondary)
    res = p.run(pil_scene, selector_config=_uncertain_cfg())
    assert res.secondary_caption == "a dog on a lawn" and "secondary" in res.signals
    certain = p.run(pil_scene, selector_config=SelectorConfig(min_alignment=0.0, min_agreement=0.0,
                                                              uncertainty_gap=0.0, use_secondary_on_uncertain=True))
    assert certain.secondary_caption is None and "secondary" not in certain.signals


def test_secondary_failure_does_not_crash_pipeline(pil_scene):
    p = CaptioningPipeline(StubCaptioner(), StubImageTextScorer(), secondary_captioner=BrokenCaptioner())
    res = p.run(pil_scene, selector_config=_uncertain_cfg())
    assert res.secondary_error and "secondary" not in res.signals and res.selection.selected_caption


def test_get_captioner_is_cached_and_validates_kind():
    a, b = get_captioner("blip", device="cpu"), get_captioner("blip", device="cpu")
    assert a is b and a.name.startswith("Salesforce/")
    with pytest.raises(ValueError):
        get_captioner("nope")


def test_blip_load_failure_gives_actionable_error(monkeypatch, pil_scene):
    import transformers

    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(transformers.BlipProcessor, "from_pretrained", boom)
    with pytest.raises(ModelLoadError) as e:
        BlipCaptioner(model_name="org/model", device="cpu").caption(pil_scene)
    assert "prepare_dataset.py --download-models" in str(e.value)
