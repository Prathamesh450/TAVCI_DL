from types import SimpleNamespace

from PIL import Image

from src.tavci import align_claims, build_tavci_report, rank_targeted_claims, transformation_provenance
from src.vision_types import Claim, ClaimVerdict, K_ATTRIBUTE, K_OBJECT, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED
from src.understanding_pipeline import CandidateOutcome


def _verdict(claim, status=SUPPORTED, verified=True):
    return ClaimVerdict(claim, status, verified, 0.7 if status == SUPPORTED else 0.0,
                        0.0 if status == SUPPORTED else 0.6, [], "test evidence")


def test_transformation_provenance_has_params_size_and_coordinate_mapping():
    result = SimpleNamespace(pil=Image.new("RGB", (40, 20)), method="gamma", params={"gamma": 0.9}, time_ms=1.25)
    row = transformation_provenance("gamma", result, (40, 20))
    assert row["dimensions"] == {"width": 40, "height": 20}
    assert row["parameters"] == {"gamma": 0.9}
    assert "identity" in row["coordinate_mapping"]
    assert row["sequence"] == [{"type": "gamma", "parameters": {"gamma": 0.9}}]


def test_claims_align_across_views_and_report_original_verdict():
    original_claim = Claim("c1", "a red car", K_OBJECT, "car", "car", candidate="original")
    trans_claim = Claim("c1", "a red car", K_OBJECT, "car", "car", candidate="sharpened")
    original = CandidateOutcome("original", "a red car", [original_claim], [_verdict(original_claim)], 1, 1, 0)
    sharpened = CandidateOutcome("sharpened", "a red car", [trans_claim], [_verdict(trans_claim)], 1, 1, 0)
    report = build_tavci_report({"original": original, "sharpened": sharpened}, "original",
                                {"sharpened": {"type": "unsharp", "parameters": {}}})
    assert report["original_is_authoritative"] is True
    assert len(report["claims"]) == 2
    assert {row["view"] for row in report["claims"]} == {"original", "sharpened"}
    assert report["claim_groups"][0]["trajectory_state"] == "stable"
    assert all(row["individual_verdict"] == SUPPORTED for row in report["claims"])
    assert report["scores_are_probabilities"] is False


def test_exact_historical_verdict_projection_does_not_match_different_atomic_properties():
    from src.claim_verifier import ClaimExtractor
    from src.tavci import _exact_verdict
    extractor = ClaimExtractor()
    historical = next(c for c in extractor.extract("A red vintage car is parked.", "original")
                      if c.kind == K_ATTRIBUTE and c.value == "red")
    current = next(c for c in extractor.extract("A blue vintage car is parked.", "gamma")
                   if c.kind == K_ATTRIBUTE and c.value == "blue")
    assert historical.assertion_key != current.assertion_key
    assert _exact_verdict(current, [_verdict(historical)]) is None


def test_uncertainty_ranking_uses_full_atomic_proposition_not_modifier_head():
    from src.claim_verifier import ClaimExtractor
    extractor = ClaimExtractor()
    red = next(c for c in extractor.extract("A red car.", "original")
               if c.kind == K_ATTRIBUTE and c.value == "red")
    blue = next(c for c in extractor.extract("A blue car.", "gamma")
                if c.kind == K_ATTRIBUTE and c.value == "blue")
    trajectories, _ = align_claims({"original": [red], "gamma": [blue]})
    ranked, selected = rank_targeted_claims(
        trajectories, [_verdict(red)], 1, original_claims=[red], strategy="uncertainty_only",
        weights={"original_uncertainty": 3, "claim_importance": 0, "inspectability": 0,
                 "original_localization": 0})
    assert selected[0]["claim"].text == "the car is blue"
    assert selected[0]["original_verdict"] is None
    assert selected[0]["priority_components"]["original_uncertainty"] == 3.0


def test_transformation_only_contradiction_is_not_admitted():
    claim = Claim("c1", "a blue truck", K_OBJECT, "truck", "truck", candidate="gamma")
    gamma = CandidateOutcome("gamma", "a blue truck", [claim], [_verdict(claim, UNSUPPORTED)], 0, 0, 1)
    report = build_tavci_report({"original": CandidateOutcome("original", "", [], [], 0, 0, 0),
                                 "gamma": gamma}, "gamma", {"gamma": {"type": "gamma"}})
    assert report["claims"][0]["view"] == "gamma"
    assert report["claims"][0]["individual_verdict"] == UNSUPPORTED
    assert report["claim_groups"][0]["trajectory_state"] == "transformation_dependent"
    assert report["final_supported_claims"] == []


def test_final_claim_lists_keep_partial_uncertain_and_unsupported_separate():
    claims = [Claim("c1", "red car", K_ATTRIBUTE, "car", "red", candidate="original"),
              Claim("c2", "blue truck", K_OBJECT, "truck", "truck", candidate="original"),
              Claim("c3", "green bus", K_ATTRIBUTE, "bus", "green", candidate="original")]
    original = CandidateOutcome("original", "caption", claims,
                                [_verdict(claims[0], PARTIAL), _verdict(claims[1], UNCERTAIN, False),
                                 _verdict(claims[2], UNSUPPORTED)], 0, 0, 1)
    report = build_tavci_report({"original": original}, "original", {})
    assert report["final_supported_claims"] == []
    assert report["final_partial_claims"] == ["red car"]
    assert report["final_uncertain_claims"] == ["blue truck"]
    assert report["final_unsupported_claims"] == ["green bus"]


def test_unverified_claim_stays_unverifiable_even_if_repeated():
    claim = Claim("c1", "a dog", K_OBJECT, "dog", "dog", candidate="original")
    unsupported_by_evidence = _verdict(claim, UNCERTAIN, verified=False)
    original = CandidateOutcome("original", "a dog", [claim], [unsupported_by_evidence], 0, 0, 0)
    report = build_tavci_report({"original": original, "denoised": original}, "original", {})
    assert report["claims"][0]["individual_verdict"] == UNCERTAIN
    assert report["claims"][0]["verified"] is False


def test_attribute_conflict_across_views_is_visible():
    red = Claim("c1", "a red car", K_ATTRIBUTE, "car", "red", candidate="original")
    blue = Claim("c1", "a blue car", K_ATTRIBUTE, "car", "blue", candidate="gamma")
    orig = CandidateOutcome("original", "a red car", [red], [_verdict(red)], 1, 1, 0)
    gamma = CandidateOutcome("gamma", "a blue car", [blue], [_verdict(blue)], 1, 1, 0)
    report = build_tavci_report({"original": orig, "gamma": gamma}, "original", {})
    assert report["claim_groups"][0]["trajectory_state"] == "conflicting"
    assert {row["value"] for row in report["claims"]} == {"red", "blue"}


def test_alignment_deduplicates_repeated_assertions_within_each_view():
    a = Claim("c1", "a red car", K_ATTRIBUTE, "car", "red", candidate="original")
    duplicate = Claim("c2", "the car is red", K_ATTRIBUTE, "car", "red", candidate="original")
    b = Claim("c1", "a red car", K_ATTRIBUTE, "car", "red", candidate="gamma")
    _, rows = align_claims({"original": [a, duplicate], "gamma": [b]})
    assert len(rows) == 2
    assert {row.view for row in rows} == {"original", "gamma"}


def test_explicit_entity_identity_aligns_changed_object_labels_as_conflict():
    sword = Claim("c1", "the object is a sword", K_OBJECT, "entity-1", "sword", candidate="original", entity_id="entity-1")
    umbrella = Claim("c1", "the object is an umbrella", K_OBJECT, "entity-1", "umbrella", candidate="gamma", entity_id="entity-1")
    trajectories, _ = align_claims({"original": [sword], "gamma": [umbrella]})
    assert len(trajectories) == 1
    assert trajectories[0].state == "conflicting"


def test_claim_that_reappears_after_an_intermediate_view_is_not_marked_stable():
    original = Claim("c1", "a red car", K_ATTRIBUTE, "car", "red", candidate="original")
    sharpened = Claim("c1", "a red car", K_ATTRIBUTE, "car", "red", candidate="sharpened")
    trajectories, _ = align_claims({"original": [original], "gamma": [], "sharpened": [sharpened]})
    assert trajectories[0].state == "disappearing"
