"""Tests for separate caption-quality diagnostics (not visual ground truth)."""
from src.caption_quality import (assess_caption_quality, build_selection_axes,
                                 compare_caption_quality, factual_reliability_summary,
                                 resolve_final_selection)
from src.claim_verifier import ClaimExtractor
from src.vision_types import Claim, ClaimVerdict, SUPPORTED, UNCERTAIN


def _assess(caption):
    parser = ClaimExtractor()
    claims = parser.extract(caption)
    return assess_caption_quality(caption, claims, parser.last_debug)


def test_caption_quality_separates_raw_length_from_quality_score():
    short = _assess("A red car.")
    padded = _assess("A red car. A red car. A red car. A red car. A red car.")
    assert "word_count_informational_only" in padded["raw_features"]
    assert padded["equal_dimension_mean"] <= short["equal_dimension_mean"]
    assert padded["raw_features"]["word_count_informational_only"] > short["raw_features"]["word_count_informational_only"]


def test_interpretive_candidates_are_reported_not_counted_as_false_claims():
    assessment = _assess("A character holds a sword, suggesting a magical or supernatural scene.")
    assert assessment["raw_features"]["interpretive_candidate_count"] == 1
    assert "not automatically called false" in assessment["limitations"][3]


def test_quality_comparison_tie_is_provisional_and_never_overrides_evidence_selection():
    assessment = _assess("A person holds a red umbrella.")
    comparison = compare_caption_quality({"original": assessment, "gamma": assessment})
    assert comparison["status"] == "provisional_tie"
    axes = build_selection_axes("original", comparison, "original")
    assert axes["evidence_preferred_candidate"] == "original"
    assert axes["caption_quality_preferred_candidate"] is None
    assert axes["final_selected_candidate"] == "original"


def test_human_preference_is_explicit_and_only_applied_by_caller_after_annotation():
    assessment = _assess("A person holds a red umbrella.")
    comparison = compare_caption_quality({"original": assessment, "gamma": assessment}, human_preference="gamma",
                                         human_preference_provenance={"verified": True, "locked": True,
                                                                      "adjudicated": True})
    assert comparison["status"] == "caller_supplied_preference_unverified"
    assert comparison["provenance_status"] == "caller_supplied_provenance_metadata_unverified"
    assert comparison["provenance_metadata_supplied"] is True
    assert comparison["annotation_record_verified"] is False
    assert comparison["verified_locked_adjudication"] is False
    assert comparison["human_preference_provenance"]["verified"] is True  # retained as input, never trusted
    assert comparison["scores_are_not_used"] is True


def test_phase20_recovered_intermediate_fragments_do_not_penalize_exact_caption_pair():
    original = ("The image depicts an anime-style character with dark hair and glowing blue eyes, "
                "wielding a sword with a glowing blade. The character is wearing a dark outfit with "
                "light accents and has a determined expression. The background is dark with shades of "
                "purple and blue, creating a dramatic and intense atmosphere.")
    denoised = ("The image depicts an anime-style character with dark hair and glowing blue eyes, "
                "wielding a sword with a glowing blade. The character is wearing a dark outfit with "
                "light accents and has a determined expression. The background is dark with shades of "
                "purple and blue, creating a moody and dramatic atmosphere.")
    assessments = [_assess(caption) for caption in (original, denoised)]
    for assessment in assessments:
        features = assessment["raw_features"]
        assert features["intermediate_fragments_recovered_as_accepted_claims"] > 0
        assert "the character is wielding" in features["recovered_parser_fragments"]
    # The recovered transitive-action fragment does not add a penalty: removing
    # only that parser intermediate produces identical diagnostics.
    parser = ClaimExtractor()
    claims = parser.extract(original)
    debug_without_recovered = dict(parser.last_debug)
    debug_without_recovered["rejected_fragments"] = [
        row for row in parser.last_debug.get("rejected_fragments", [])
        if row.get("fragment") != "the character is wielding"
    ]
    baseline = assess_caption_quality(original, claims, debug_without_recovered)
    assert assessments[0]["dimension_scores_1_to_5"] == baseline["dimension_scores_1_to_5"]


def test_genuinely_unrecovered_malformed_candidate_still_penalizes_quality():
    parser = ClaimExtractor()
    caption = "A red car."
    claims = parser.extract(caption)
    parser_debug = {"rejected_fragments": [{"candidate_type": "incomplete_attribute",
                                             "fragment": "there is a moody"}]}
    assessment = assess_caption_quality(caption, claims, parser_debug)
    assert assessment["raw_features"]["malformed_or_incomplete_parser_candidates"] == 1
    assert assessment["dimension_scores_1_to_5"]["coherence"] == 4.0


def test_final_selection_rationale_tracks_eligible_human_override():
    selection = resolve_final_selection("gamma", "evidence-supported preference", "denoised",
                                        ["gamma", "denoised"])
    assert selection["selected"] == "denoised"
    assert selection["changed_by_human_preference"] is True
    assert "Eligible caller-supplied human preference selected `denoised`" in selection["final_selection_rationale"]
    assert selection["evidence_selector_rationale"] == "evidence-supported preference"


def test_final_selection_rationale_when_preference_unchanged_or_ineligible():
    same = resolve_final_selection("gamma", "evidence-supported preference", "gamma", ["gamma", "denoised"])
    assert same["selected"] == "gamma"
    assert same["changed_by_human_preference"] is False
    rejected = resolve_final_selection("gamma", "evidence-supported preference", "denoised", ["gamma"])
    assert rejected["selected"] == "gamma"
    assert rejected["human_preference_applied"] is False
    assert "not evidence-eligible" in rejected["final_selection_rationale"]


def test_provisional_quality_axis_can_disagree_with_evidence_without_changing_final_selection():
    original = _assess("A character holds a sword.")
    denoised = _assess("A character holds a sword, with flowing dark hair.")
    comparison = compare_caption_quality({"original": original, "denoised": denoised},
                                         provisional_preference="denoised")
    axes = build_selection_axes("original", comparison, "original")
    assert axes["caption_quality_preferred_candidate"] == "denoised"
    assert axes["caption_quality_status"] == "caller_supplied_provisional_quality_assessment"
    assert axes["final_selected_candidate"] == "original"
    assert "not human annotation" in comparison["assessment_source"]


def test_factual_reliability_and_quality_are_separate_in_serialized_candidate():
    claim = Claim("c1", "there is a car", "object", "car", "car")
    verified = ClaimVerdict(claim, SUPPORTED, True, 0.8, 0.0)
    uncertain_claim = Claim("c2", "the car is red", "attribute", "car", "red")
    uncertain = ClaimVerdict(uncertain_claim, UNCERTAIN, False, 0.0, 0.0)
    summary = factual_reliability_summary([verified, uncertain], [
        {"candidate_type": "interpretive_candidate", "source_text": "mysterious"}])
    assert summary["status_counts"][SUPPORTED] == 1
    assert summary["status_counts"][UNCERTAIN] == 1
    assert summary["interpretive_candidates_are_not_automatically_unsupported"] is True
    quality = _assess("A red car.")
    assert summary.keys().isdisjoint(quality.keys())

