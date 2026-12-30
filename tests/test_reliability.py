"""Reliability signals and the adaptive selector (pure logic, no models)."""
from __future__ import annotations

import numpy as np
import pytest

from config import SelectorConfig
from src.caption_selector import AdaptiveCaptionSelector
from src.reliability_analyzer import (ReliabilityAnalyzer, LexicalEmbedder, content_words,
                                      jaccard_similarity)
from tests.conftest import FakeScorer, make_sig


# --------------------------------------------------------------------------- #
# Text utilities / analyzer
# --------------------------------------------------------------------------- #
def test_content_words_stopwords_and_plurals():
    assert content_words("A dog is running on the grass") == {"dog", "running", "grass"}
    assert content_words("two dogs and a dog") == {"dog"}
    assert jaccard_similarity(set(), set()) == 1.0
    assert jaccard_similarity({"a"}, {"b"}) == 0.0


def test_pairwise_similarity_properties():
    an = ReliabilityAnalyzer(embedder=LexicalEmbedder())
    texts = ["a dog runs on grass", "a dog runs on grass.", "a man rides a bike"]
    s = an.pairwise_similarity(texts)
    assert np.allclose(s, s.T) and np.allclose(np.diag(s), 1.0)
    assert s[0, 1] == 1.0, "wording identical after normalisation"
    assert s[0, 2] < 0.3 < s[0, 1]


def test_analyze_computes_all_signals(pil_scene):
    caps = {"original": "a dog runs on grass", "denoised": "a dog runs on grass",
            "gamma": "a cat sits on a sofa"}
    scorer = FakeScorer({"dog": 0.31, "cat": 0.18, "a photo of dog": 0.30, "a photo of cat": 0.10,
                         "a photo of sofa": 0.09, "a photo of grass": 0.28, "a photo of running": 0.27,
                         "a photo of sit": 0.1, "a photo of sits": 0.1, "a photo of runs": 0.27})
    sig = ReliabilityAnalyzer(scorer, LexicalEmbedder()).analyze(
        pil_scene, caps, severity={"gamma": 0.4}, quality={"gamma": {"mean_brightness": 90.0}})
    assert sig["original"].sensitivity == 0.0 and sig["original"].severity == 0.0
    assert sig["denoised"].sensitivity == 0.0, "identical caption -> no sensitivity"
    assert sig["gamma"].sensitivity > 0.5
    assert sig["original"].clip_cosine == pytest.approx(0.31)
    assert sig["gamma"].clip_cosine == pytest.approx(0.18)
    assert set(sig["gamma"].added_words) == {"cat", "sit", "sofa"} and "dog" in sig["gamma"].removed_words
    assert sig["gamma"].severity == 0.4 and sig["gamma"].quality["mean_brightness"] == 90.0
    # the original and its identical copy agree with each other more than with 'gamma'
    assert sig["original"].agreement > sig["gamma"].agreement
    assert sig["gamma"].reference_support_mean is not None and sig["gamma"].added_word_support


def test_analyze_without_clip_leaves_clip_fields_none(pil_scene):
    sig = ReliabilityAnalyzer(None).analyze(pil_scene, {"original": "a dog", "gamma": "a cat"})
    assert all(s.clip_cosine is None for s in sig.values())
    assert sig["gamma"].added_word_support == {}


def test_analyze_requires_reference(pil_scene):
    with pytest.raises(KeyError):
        ReliabilityAnalyzer(None).analyze(pil_scene, {"gamma": "x"})


def test_signals_dict_roundtrip():
    s = make_sig("gamma", "a cat", 0.2, added_words=["cat"], added_word_support={"cat": 0.1})
    from src.reliability_analyzer import CandidateSignals
    assert CandidateSignals.from_dict(s.to_dict()) == s


# --------------------------------------------------------------------------- #
# Selector
# --------------------------------------------------------------------------- #
def _orig(clip=0.28):
    return make_sig("original", "a dog runs on grass", clip, agreement=0.9)


def test_original_retained_when_enhanced_caption_is_identical():
    sigs = {"original": _orig(), "denoised": make_sig("denoised", "a dog runs on grass", 0.28, severity=0.1)}
    r = AdaptiveCaptionSelector().select(sigs)
    assert r.selected_key == "original" and r.status == "original_retained" and not r.harmful
    assert "denoised" in r.rejected and "identical" in r.rejected["denoised"]


def test_enhanced_caption_selected_when_evidence_is_clearly_better():
    sigs = {"original": make_sig("original", "a blurry thing", 0.18, agreement=0.8),
            "sharpened": make_sig("sharpened", "a dog runs on grass", 0.32, agreement=0.85,
                                  sensitivity=0.2, severity=0.1)}
    r = AdaptiveCaptionSelector().select(sigs)
    assert r.selected_key == "sharpened" and r.status == "enhanced_selected"
    assert r.scores["sharpened"].total > r.scores["original"].total
    assert any("exceeds the original" in line for line in r.explanation)
    assert "original" in r.rejected


def test_harmful_enhancement_is_flagged_and_never_selected():
    sigs = {"original": _orig(0.31),
            "gamma": make_sig("gamma", "a cat on a sofa", 0.22, agreement=0.95, sensitivity=0.7, severity=0.0)}
    r = AdaptiveCaptionSelector().select(sigs)
    assert "gamma" in r.harmful and r.selected_key == "original"
    assert "potentially harmful" in r.rejected["gamma"]
    assert any("harmful" in line.lower() for line in r.explanation)


def test_weakly_supported_added_words_flag_harm():
    g = make_sig("denoised", "a dog and a zebra on grass", 0.28, sensitivity=0.15, added_words=["zebra"],
                 added_word_support={"zebra": 0.05}, reference_support_mean=0.25)
    r = AdaptiveCaptionSelector().select({"original": _orig(0.29), "denoised": g})
    assert "denoised" in r.harmful and "zebra" in r.harmful["denoised"][0]


def test_harm_check_can_be_disabled():
    sigs = {"original": _orig(0.31),
            "gamma": make_sig("gamma", "a cat on a sofa", 0.22, sensitivity=0.7)}
    r = AdaptiveCaptionSelector(SelectorConfig(enable_harm_check=False)).select(sigs)
    assert not r.harmful


def test_uncertainty_flags():
    low = AdaptiveCaptionSelector().select({"original": make_sig("original", "x y", 0.10, agreement=0.9)})
    assert low.uncertain and any("alignment" in s for s in low.uncertainty_reasons)
    disagree = AdaptiveCaptionSelector().select({"original": make_sig("original", "x y", 0.30, agreement=0.2)})
    assert disagree.uncertain and any("disagree" in s for s in disagree.uncertainty_reasons)
    close = AdaptiveCaptionSelector(SelectorConfig(switch_margin=0.5, uncertainty_gap=0.05)).select({
        "original": make_sig("original", "a dog runs", 0.28),
        "gamma": make_sig("gamma", "a puppy sprints", 0.28, sensitivity=0.0, severity=0.0)})
    assert close.uncertain and any("close call" in s for s in close.uncertainty_reasons)
    ok = AdaptiveCaptionSelector().select({"original": _orig()})
    assert not ok.uncertain


def test_missing_clip_evidence_is_reported_not_fatal():
    r = AdaptiveCaptionSelector().select({"original": make_sig("original", "a dog", None),
                                          "gamma": make_sig("gamma", "a cat", None, sensitivity=0.5)})
    assert not r.clip_available and r.uncertain
    assert all(np.isfinite(s.total) and s.alignment is None for s in r.scores.values())
    assert AdaptiveCaptionSelector(SelectorConfig(ignore_clip=True)).select({"original": _orig()}).clip_available is False


def test_scores_are_bounded_and_weights_are_normalised():
    sigs = {"original": _orig(), "denoised": make_sig("denoised", "a dog on grass", 0.30, sensitivity=0.3, severity=0.2)}
    a = AdaptiveCaptionSelector(SelectorConfig(w_clip=.5, w_agreement=.25, w_stability=.15, w_quality=.1)).select(sigs)
    b = AdaptiveCaptionSelector(SelectorConfig(w_clip=5, w_agreement=2.5, w_stability=1.5, w_quality=1)).select(sigs)
    for k in sigs:
        assert 0.0 <= a.scores[k].total <= 1.0
        assert a.scores[k].total == pytest.approx(b.scores[k].total)
    assert a.selected_key == b.selected_key


def test_invalid_weights_and_missing_original():
    cfg = SelectorConfig(w_clip=0, w_agreement=0, w_stability=0, w_quality=0)
    with pytest.raises(ValueError):
        AdaptiveCaptionSelector(cfg).select({"original": _orig()})
    with pytest.raises(KeyError):
        AdaptiveCaptionSelector().select({"gamma": make_sig("gamma", "x", 0.2)})


def test_switch_margin_controls_decision():
    sigs = {"original": make_sig("original", "a thing", 0.22, agreement=0.8),
            "sharpened": make_sig("sharpened", "a dog on grass", 0.27, agreement=0.8, sensitivity=0.1, severity=0.05)}
    assert AdaptiveCaptionSelector(SelectorConfig(switch_margin=0.0)).select(sigs).selected_key == "sharpened"
    assert AdaptiveCaptionSelector(SelectorConfig(switch_margin=1.0)).select(sigs).selected_key == "original"


def test_secondary_candidate_can_win_and_has_status():
    sigs = {"original": make_sig("original", "a blob", 0.15, agreement=0.4),
            "secondary": make_sig("secondary", "a dog on grass", 0.33, agreement=0.6, sensitivity=0.3)}
    r = AdaptiveCaptionSelector().select(sigs)
    assert r.selected_key == "secondary" and r.status == "secondary_selected"


def test_ties_resolve_to_original_and_result_is_json_ready():
    import json
    sigs = {"original": _orig(), "denoised": make_sig("denoised", "a dog runs on grass", 0.28)}
    r = AdaptiveCaptionSelector(SelectorConfig(switch_margin=0.0)).select(sigs)
    assert r.selected_key == "original"
    json.dumps(r.to_dict())
