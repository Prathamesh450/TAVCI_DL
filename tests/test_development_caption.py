from types import SimpleNamespace

import pytest
import json

from src.claim_verifier import ClaimExtractor
from src.development_caption import (DEVELOPMENT_EXTRACTION_POLICY, RECONSTRUCTION_POLICY,
                                    DevelopmentClaimExtractor, reconstruct_caption,
                                    validate_reconstruction)
from src.vision_types import (Claim, ClaimVerdict, Evidence, K_ACTION, K_ATTRIBUTE, K_OBJECT,
                              K_SCENE, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED)


class _StructuredToolbox:
    """Local, non-simulated contract double for text/image VLM requests."""
    def __init__(self, response_text):
        self.generator = SimpleNamespace(model_id="local-qwen-test", provider="test-local",
                                         family="qwen", local=True, remote=False,
                                         capabilities={"caption", "vqa", "json"}, simulated=False)
        self.response_text = response_text
        self.calls = []

    def call(self, model, images, prompt, **kwargs):
        self.calls.append({"model": model, "images": list(images), "prompt": prompt, **kwargs})
        text = (self.response_text.pop(0) if isinstance(self.response_text, list)
                else self.response_text)
        return SimpleNamespace(text=text, simulated=False, latency_ms=1.0,
                               model_id=model.model_id, provider=model.provider, remote=False)


def _char_span(text, quote, start_at=0):
    start = text.index(quote, start_at)
    return [start, start + len(quote)]


def _structured_entity(caption, entity_id, head, entity_type, mention):
    return {"entity_id": entity_id, "head": head, "entity_type": entity_type,
            "mention_quote": mention, "mention_span": _char_span(caption, mention),
            "visible_in_image": True}


def _structured_claim(caption, *, kind, entity_id, subject, prop="", value="", obj="",
                      object_entity_id="", quote=None, qualifiers=(), polarity=1,
                      quantifier="", ambiguity="none"):
    quote = quote or caption
    return {"kind": kind, "entity_id": entity_id, "subject": subject,
            "property_name": prop, "value": value, "object": obj,
            "object_entity_id": object_entity_id, "polarity": polarity,
            "quantifier": quantifier, "qualifiers": list(qualifiers),
            "ambiguity_status": ambiguity, "quote": quote,
            "span": _char_span(caption, quote)}


def _extract_structured(caption, entities, claims):
    payload = {"schema": "tavci-structured-caption-claims-v3",
               "captions": [{"caption_id": "original", "entities": entities, "claims": claims}]}
    tb = _StructuredToolbox(json.dumps(payload))
    extractor = DevelopmentClaimExtractor()
    out = extractor.extract_captions_with_model({"original": caption}, tb)
    return extractor, out["original"], tb


KNOWN_CAPTION = ("An anime-style drawing of a man with a sword. "
                 "He has blue eyes and is wearing a black jacket.")


def _claim(text, kind=K_OBJECT, subject="", value="", obj="", *, candidate="original",
           source_caption="caption", property_name="", transformation_id=""):
    return Claim("", text, kind, subject, value, obj, "medium", source_caption, candidate,
                 property_name=property_name, transformation_id=transformation_id,
                 transformation_provenance={"id": transformation_id} if transformation_id else {})


def _verdict(claim, status=SUPPORTED, *, direction=1, verified=True, simulated=False,
             view="original", independent=True):
    evidence = Evidence("vlm:qwen", "targeted_original_image_inspection", direction, 0.0,
                        "machine-visible evidence: synthetic test fixture", "qwen-test",
                        independent=independent, view=view, simulated=simulated)
    return ClaimVerdict(claim, status, verified, 0.0, 0.0, [evidence], "synthetic contract fixture")


def _outcome(caption, verdicts):
    return SimpleNamespace(caption=caption, verdicts=verdicts)


def test_phase26_reproduces_legacy_malformed_claims_and_repairs_known_caption():
    old = ClaimExtractor()
    old_claims = old.extract(KNOWN_CAPTION)
    assert len(old_claims) == 10
    assert any(c.text == "there is a style" for c in old_claims)
    assert any(c.text == "the eye is wearing the jacket" for c in old_claims)

    extractor = DevelopmentClaimExtractor()
    claims = extractor.extract(KNOWN_CAPTION)
    texts = {c.text for c in claims}
    assert "The image is an anime-style drawing" in texts
    assert "the man has blue eyes" in texts
    assert "the man is wearing the jacket" in texts
    assert "the jacket is black" in texts
    assert "the man is holding the sword" not in texts
    assert not any("style" in c.subject for c in claims)
    assert not any("eye is wearing" in c.text for c in claims)
    assert extractor.last_debug["parser"] == DEVELOPMENT_EXTRACTION_POLICY
    assert extractor.last_debug["model_call_count"] == 0
    assert all(row["traceable"] and row["source_text"] for row in extractor.last_debug["source_trace"])


@pytest.mark.parametrize("caption, expected", [
    ("A man is holding a red umbrella.", {("man", "hold", "umbrella"), ("umbrella", "red", "red")}),
    ("A woman has green eyes and wears a coat.", {("woman", "eye_color", "green"), ("woman", "wear", "coat")}),
    ("A man. He is wearing a red coat.", {("man", "wear", "coat"), ("coat", "red", "red")}),
])
def test_extractor_associates_simple_subjects_attributes_and_actions(caption, expected):
    claims = DevelopmentClaimExtractor().extract(caption)
    actual = {(c.subject, c.property_name or c.value, c.object or c.value) for c in claims}
    assert expected <= actual


def test_ambiguous_pronoun_is_rejected_with_reason_instead_of_arbitrary_link():
    extractor = DevelopmentClaimExtractor()
    claims = extractor.extract("A man saw another man. He is wearing a red coat.")
    assert not any(c.kind == K_ACTION and c.value == "wear" for c in claims)
    assert any(row["candidate_type"] == "unresolved_coreference"
               for row in extractor.last_debug["rejected_fragments"])


def test_plural_or_nonhuman_pronoun_does_not_get_attached_to_first_person():
    extractor = DevelopmentClaimExtractor()
    claims = extractor.extract("A man and a woman are visible. They are carrying a box.")
    assert not any(c.kind == K_ACTION and c.value == "carry" for c in claims)
    assert any(row["candidate_type"] == "unresolved_coreference"
               for row in extractor.last_debug["rejected_fragments"])


def test_claim_source_spans_and_stable_ids_are_reproducible():
    one, two = DevelopmentClaimExtractor(), DevelopmentClaimExtractor()
    c1, c2 = one.extract(KNOWN_CAPTION), two.extract(KNOWN_CAPTION)
    assert [(c.id, c.assertion_key) for c in c1] == [(c.id, c.assertion_key) for c in c2]
    assert all(row["traceable"] and 0 <= row["source_span"][0] < row["source_span"][1]
               for row in one.last_debug["source_trace"])


def test_reconstruction_removes_explicit_contradiction_and_keeps_uncertain_distinct():
    correct = _claim("a red circle", K_OBJECT, "image", "circle", source_caption="a red circle")
    wrong = _claim("a purple star", K_OBJECT, "image", "star", source_caption="a purple star")
    unsure = _claim("a yellow square", K_ATTRIBUTE, "square", "yellow", source_caption="a yellow square")
    result = reconstruct_caption("Draft", "original", {
        "original": _outcome("Draft", [_verdict(correct),
            _verdict(wrong, UNSUPPORTED, direction=-1),
            _verdict(unsure, UNCERTAIN, direction=0, verified=False)]),
    })
    assert result.status == "reconstructed"
    assert "circle" in result.text
    assert result.content_plan["removed_contradicted"][0]["claim"] == "a purple star"
    assert result.content_plan["omitted_uncertain"][0]["claim"] == "a yellow square"
    assert "purple" not in result.text and "yellow" not in result.text


def test_supported_transformation_only_detail_requires_original_image_evidence_and_keeps_provenance():
    base = _claim("a bicycle", K_OBJECT, "image", "bicycle")
    novel = _claim("a basket on bicycle", K_OBJECT, "bicycle", "basket", candidate="sharpened",
                   source_caption="A bicycle with a basket.", transformation_id="sharpened")
    result = reconstruct_caption("A bicycle.", "original", {
        "original": _outcome("A bicycle.", [_verdict(base)]),
        "sharpened": _outcome("A bicycle with a basket.", [_verdict(novel)]),
    })
    assert result.content_plan["added"][0]["claim"] == "a basket on bicycle"
    assert result.content_plan["added"][0]["sources"][0]["transformation_id"] == "sharpened"

    transformed_only = _claim("a brick wall", K_OBJECT, "image", "wall", candidate="gamma",
                              source_caption="A brick wall.", transformation_id="gamma")
    blocked = reconstruct_caption("A bicycle.", "original", {
        "gamma": _outcome("A brick wall.", [_verdict(transformed_only, view="gamma")]),
    })
    assert not blocked.content_plan["added"]
    assert not blocked.text


def test_conflicting_correlated_candidates_are_unresolved_not_majority_voted():
    claim1 = _claim("a red circle", K_ATTRIBUTE, "circle", "red", property_name="color")
    claim2 = _claim("a red circle", K_ATTRIBUTE, "circle", "red", property_name="color", candidate="bright")
    result = reconstruct_caption("A red circle.", "original", {
        "original": _outcome("A red circle.", [_verdict(claim1)]),
        "bright": _outcome("A red circle.", [_verdict(claim2, UNSUPPORTED, direction=-1)]),
    })
    assert result.content_plan["unresolved"]
    assert not result.text


def test_simulated_and_non_original_evidence_cannot_authorize_caption_content():
    claim = _claim("a red circle", K_ATTRIBUTE, "circle", "red", property_name="color")
    outcomes = {"original": _outcome("A red circle.", [
        _verdict(claim, simulated=True),
        _verdict(claim, view="sharpened"),
    ])}
    result = reconstruct_caption("Draft", "original", outcomes)
    assert not result.text
    assert result.content_plan["not_assessed"] or result.content_plan["omitted_uncertain"]


def test_unverified_self_assessment_is_marked_non_independent_not_human_truth():
    claim = _claim("a red circle", K_ATTRIBUTE, "circle", "red", property_name="color")
    result = reconstruct_caption("Draft", "original", {
        "original": _outcome("Draft", [_verdict(claim, verified=False, independent=False)]),
    })
    row = result.content_plan["retained"][0]
    assert row["independence"] == "not_independent_self_assessment"
    assert result.to_dict()["human_verified"] is False
    assert result.to_dict()["model_assisted"] is True
    assert result.to_dict()["independent_evidence"] is False


def test_deterministic_realizer_does_not_invent_and_validator_rejects_added_claims():
    circle = _claim("a circle", K_OBJECT, "image", "circle")
    result = reconstruct_caption("A circle.", "original", {
        "original": _outcome("A circle.", [_verdict(circle)]),
    })
    assert validate_reconstruction(result.text + " A purple star appears.", [_verdict(circle)])[
        "status"] == "failed"
    assert "purple star" not in result.text


def test_original_and_selected_raw_captions_and_inputs_are_never_mutated():
    original, selected = "A red circle.", "A circle and an invented purple star."
    circle = _claim("a red circle", K_OBJECT, "image", "circle", source_caption=selected,
                    candidate="sharpened")
    outcomes = {"sharpened": _outcome(selected, [_verdict(circle)])}
    before = {key: value.caption for key, value in outcomes.items()}
    result = reconstruct_caption(original, "sharpened", outcomes)
    assert original == "A red circle."
    assert outcomes["sharpened"].caption == before["sharpened"]
    assert result.policy_id == RECONSTRUCTION_POLICY


def test_partial_evidence_is_recorded_separately_and_not_falsely_rewritten():
    claim = _claim("a vehicle", K_OBJECT, "image", "vehicle")
    verdict = _verdict(claim, PARTIAL)
    verdict.broadened_to = "an object"
    result = reconstruct_caption("A vehicle.", "original", {
        "original": _outcome("A vehicle.", [verdict]),
    })
    assert result.content_plan["qualified"]
    assert result.text == ""


def test_no_supported_change_returns_explicit_abstention():
    claim = _claim("a purple star", K_OBJECT, "image", "star")
    result = reconstruct_caption("A scene.", "original", {
        "original": _outcome("A scene.", [_verdict(claim, UNCERTAIN, direction=0, verified=False)]),
    })
    assert result.status == "no_supported_change"
    assert not result.text
    assert result.validation["status"] == "not_run"
    assert result.validation["validation_call_count"] == 0
    assert "No claim passed positive original-image evidence admission" in result.validation["reason"]


@pytest.mark.parametrize("label, claim_text, kind, subject, value, status, direction, expected_bucket", [
    ("invented_object", "a purple star", K_OBJECT, "image", "star", UNSUPPORTED, -1, "removed_contradicted"),
    ("wrong_colour", "a blue circle", K_ATTRIBUTE, "circle", "blue", UNSUPPORTED, -1, "removed_contradicted"),
    ("wrong_count", "there are three circles", "count", "circle", "3", UNSUPPORTED, -1, "removed_contradicted"),
    ("wrong_relation", "the circle is left of the square", "relation", "circle", "left", UNSUPPORTED, -1, "removed_contradicted"),
    ("uncertain_detail", "a small mark is a label", K_ATTRIBUTE, "mark", "label", UNCERTAIN, 0, "omitted_uncertain"),
])
def test_controlled_failure_modes_are_audited_without_calling_them_model_effectiveness(
        label, claim_text, kind, subject, value, status, direction, expected_bucket):
    claim = _claim(claim_text, kind, subject, value, obj=("square" if kind == "relation" else ""))
    result = reconstruct_caption("Injected development caption.", "original", {
        "original": _outcome("Injected development caption.", [
            _verdict(claim, status, direction=direction, verified=(status != UNCERTAIN))]),
    })
    assert result.content_plan[expected_bucket], label
    assert result.to_dict()["human_verified"] is False


def test_duplicate_semantic_claims_from_correlated_views_are_single_plan_item():
    first = _claim("a red circle", K_ATTRIBUTE, "circle", "red", property_name="color")
    second = _claim("the circle is red", K_ATTRIBUTE, "circle", "red", candidate="gamma",
                    property_name="color", transformation_id="gamma")
    # Canonical identity is stable across paraphrases because the typed assertion is identical.
    assert first.assertion_key == second.assertion_key
    result = reconstruct_caption("A red circle.", "original", {
        "original": _outcome("A red circle.", [_verdict(first)]),
        "gamma": _outcome("The circle is red.", [_verdict(second)]),
    })
    assert len(result.content_plan["retained"]) == 1
    assert len(result.content_plan["retained"][0]["sources"]) == 2


def test_omitted_supported_fact_can_be_added_only_after_original_image_assessment():
    circle = _claim("a red circle", K_OBJECT, "image", "circle")
    triangle = _claim("a green triangle", K_OBJECT, "image", "triangle", candidate="sharpened",
                      transformation_id="sharpened", source_caption="A red circle and a green triangle.")
    result = reconstruct_caption("A red circle.", "original", {
        "original": _outcome("A red circle.", [_verdict(circle)]),
        "sharpened": _outcome("A red circle and a green triangle.", [_verdict(triangle)]),
    })
    assert result.content_plan["added"][0]["claim"] == "a green triangle"
    assert "triangle" in result.text


def test_missing_or_failed_assessments_remain_not_assessed():
    claim = _claim("a green triangle", K_OBJECT, "image", "triangle")
    result = reconstruct_caption("A scene.", "original", {
        "original": _outcome("A scene.", []),
        "sharpened": _outcome("A scene with a triangle.", [_verdict(claim, UNCERTAIN, direction=0,
                                                                           verified=False)]),
    })
    assert result.content_plan["not_assessed"] or result.content_plan["omitted_uncertain"]
    assert "triangle" not in result.text


def test_claim_represented_as_unsupported_is_not_accepted_from_positive_detector_of_other_claim():
    false_claim = _claim("a blue circle", K_ATTRIBUTE, "circle", "blue", property_name="color")
    # No direction=-1 evidence means the status alone is not enough to remove it.
    status_only = ClaimVerdict(false_claim, UNSUPPORTED, True, 0.0, 0.0, [], "no source")
    result = reconstruct_caption("A blue circle.", "original", {
        "original": _outcome("A blue circle.", [status_only]),
    })
    assert not result.content_plan["removed_contradicted"]
    assert result.content_plan["not_assessed"]


def test_policy_is_development_only_and_extraction_makes_no_extra_model_call():
    from src.development_caption import caption_text_diff, load_development_caption_policy
    policy = load_development_caption_policy()
    assert policy["schema"] == "tavci-caption-improvement-development-v6"
    assert policy["scope"]["frozen_research_conditions"] is False
    assert policy["verification"]["prompt_version"] == "development-neutral-observation-first-v1"
    assert policy["verification"]["assessment_method"] == "tavci-neutral-probe-comparison-v1"
    assert "asserted values are withheld" in policy["verification"]["batching"]
    assert policy["reconstruction"]["no_automatic_retry"] is True
    assert policy["execution_profiles"]["qwen_only_lightweight"]["preserve_dip_candidates"] is True
    assert policy["execution_profiles"]["qwen_only_lightweight"]["evidence_independence"] is False
    extractor = DevelopmentClaimExtractor()
    extractor.extract("A blue square.")
    assert extractor.last_debug["model_call_count"] == 0
    diff = caption_text_diff("A blue square.", "A red square.")
    assert "-blue" in diff and "+red" in diff
    assert caption_text_diff("Same.", "Same.") == "No textual changes from the original caption."


def test_structured_extraction_keeps_atomic_multicolour_entities_actions_and_relations():
    caption = "A cat with orange and white fur is hiding under a couch."
    entities = [_structured_entity(caption, "cat-1", "cat", "animal", "A cat"),
                _structured_entity(caption, "couch-1", "couch", "object", "a couch")]
    color_quote = "A cat with orange and white fur"
    claims = [
        _structured_claim(caption, kind=K_OBJECT, entity_id="cat-1", subject="cat",
                          value="cat", quote="A cat"),
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="cat-1", subject="cat",
                          prop="fur_color", value="orange", quote=color_quote,
                          qualifiers=("fur_patch",)),
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="cat-1", subject="cat",
                          prop="fur_color", value="white", quote=color_quote,
                          qualifiers=("fur_patch",)),
        _structured_claim(caption, kind=K_ACTION, entity_id="cat-1", subject="cat",
                          value="hide", quote="A cat with orange and white fur is hiding"),
        _structured_claim(caption, kind="relation", entity_id="cat-1", subject="cat",
                          prop="spatial_relation", value="under", obj="couch",
                          object_entity_id="couch-1",
                          quote="A cat with orange and white fur is hiding under a couch"),
    ]
    extractor, accepted, tb = _extract_structured(caption, entities, claims)
    assert len(tb.calls) == 1
    assert tb.calls[0]["images"] == []  # extraction is text-only; verification receives the image separately
    assert tb.calls[0]["json_mode"] is True and tb.calls[0]["temperature"] == 0.0
    assert {claim.value for claim in accepted if claim.property_name == "fur_color"} == {"orange", "white"}
    assert all(claim.source_caption_id == "original" and
               caption[claim.source_span_start:claim.source_span_end] == claim.source_quote
               for claim in accepted)
    assert any(claim.kind == K_ACTION and claim.text == "The cat is hiding." for claim in accepted)
    assert any(claim.kind == "relation" and claim.object_entity_id == "couch-1" for claim in accepted)
    assert extractor.last_debug["execution_status"] == "completed"
    # Orange and white patches are compatible, not a whole-object color conflict.
    supported = [_verdict(claim, independent=False) for claim in accepted]
    result = reconstruct_caption(caption, "original", {"original": _outcome(caption, supported)})
    assert "orange and white fur patches" in result.text
    assert not result.content_plan["unresolved"]


def test_structured_v3_resolves_unique_quotes_and_keeps_shape_attributes_bound():
    caption = ("The image shows three geometric shapes: a red circle, a blue square, and a green triangle. "
               "The shapes are placed side by side against a white background.")
    entities = [
        {"entity_id": "circle-1", "head": "circle", "entity_type": "object",
         "mention_quote": "red circle", "visible_in_image": True},
        {"entity_id": "square-1", "head": "square", "entity_type": "object",
         "mention_quote": "blue square", "visible_in_image": True},
        {"entity_id": "triangle-1", "head": "triangle", "entity_type": "object",
         "mention_quote": "green triangle", "visible_in_image": True},
        {"entity_id": "shapes-1", "head": "shapes", "entity_type": "other",
         "mention_quote": "three geometric shapes", "visible_in_image": True},
        {"entity_id": "background-1", "head": "background", "entity_type": "scene",
         "mention_quote": "white background", "visible_in_image": True},
    ]
    claims = []
    for entity_id, subject, color in (("circle-1", "circle", "red"),
                                     ("square-1", "square", "blue"),
                                     ("triangle-1", "triangle", "green")):
        claims.extend([
            {"kind": "object", "entity_id": entity_id, "subject": subject,
             "property_name": "", "value": subject, "object": "", "object_entity_id": "",
             "polarity": 1, "quantifier": "", "qualifiers": [], "ambiguity_status": "none",
             "quote": color + " " + subject},
            {"kind": "attribute", "entity_id": entity_id, "subject": subject,
             "property_name": "color", "value": color, "object": "", "object_entity_id": "",
             "polarity": 1, "quantifier": "", "qualifiers": [], "ambiguity_status": "none",
             "quote": color + " " + subject},
        ])
    claims.extend([
        {"kind": "count", "entity_id": "shapes-1", "subject": "shapes", "property_name": "count",
         "value": "three", "object": "", "object_entity_id": "", "polarity": 1,
         "quantifier": "three", "qualifiers": [], "ambiguity_status": "none",
         "quote": "three geometric shapes"},
        {"kind": "relation", "entity_id": "shapes-1", "subject": "shapes",
         "property_name": "spatial_relation", "value": "side by side", "object": "",
         "object_entity_id": "", "polarity": 1, "quantifier": "", "qualifiers": [],
         "ambiguity_status": "none", "quote": "shapes are placed side by side"},
        {"kind": "attribute", "entity_id": "background-1", "subject": "background",
         "property_name": "color", "value": "white", "object": "", "object_entity_id": "",
         "polarity": 1, "quantifier": "", "qualifiers": [], "ambiguity_status": "none",
         "quote": "white background"},
    ])
    extractor, accepted, tb = _extract_structured(caption, entities, claims)
    assert tb.calls[0]["images"] == []
    assert extractor.last_debug["extractor_id"] == DEVELOPMENT_EXTRACTION_POLICY
    assert len(accepted) == 9
    attrs = {(c.subject, c.value) for c in accepted if c.kind == K_ATTRIBUTE}
    assert {("circle", "red"), ("square", "blue"), ("triangle", "green"), ("background", "white")} <= attrs
    assert not ("square", "red") in attrs
    assert any(c.kind == "count" and c.quantifier == "three" for c in accepted)
    relation = next(c for c in accepted if c.kind == "relation")
    assert relation.text == "The shapes are arranged side by side."
    assert all(c.source_quote == caption[c.source_span_start:c.source_span_end] for c in accepted)
    assert extractor.last_debug["source_traceability"].startswith("exact unique quote")


def test_structured_v3_repeated_quote_abstains_and_does_not_fall_back():
    caption = "A red circle sits by a red circle."
    payload = {"schema": "tavci-structured-caption-claims-v3", "captions": [{
        "caption_id": "original",
        "entities": [{"entity_id": "c1", "head": "circle", "entity_type": "object",
                      "mention_quote": "red circle", "visible_in_image": True}],
        "claims": [{"kind": "attribute", "entity_id": "c1", "subject": "circle",
                    "property_name": "color", "value": "red", "object": "", "object_entity_id": "",
                    "polarity": 1, "quantifier": "", "qualifiers": [], "ambiguity_status": "none",
                    "quote": "red circle"}]}]}
    tb = _StructuredToolbox(json.dumps(payload))
    extractor = DevelopmentClaimExtractor()
    assert extractor.extract_captions_with_model({"original": caption}, tb)["original"] == []
    assert "unique exact mention quote" in extractor.last_debug["rejected_candidates"]["original"][0]["reason"]
    assert extractor.last_debug["fallback"] == "abstain"


def test_structured_v3_recovers_only_unique_visible_entity_binding_from_claim():
    caption = "A red circle is visible."
    entity = _structured_entity(caption, "e1", "circle", "unsupported_shape_type", "red circle")
    claim = _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="e1", subject="circle",
                              prop="color", value="red", quote="red circle")
    extractor, accepted, _ = _extract_structured(caption, [entity], [claim])
    assert len(accepted) == 1 and accepted[0].text == "The circle is red."
    assert extractor.last_debug["entity_binding_recovery"]["original"] == ["e1"]

    repeated = "A red circle is beside a blue circle."
    entity = _structured_entity(repeated, "e1", "circle", "unsupported_shape_type", "red circle")
    claim = _structured_claim(repeated, kind=K_ATTRIBUTE, entity_id="e1", subject="circle",
                              prop="color", value="red", quote="red circle")
    extractor, accepted, _ = _extract_structured(repeated, [entity], [claim])
    assert accepted == []
    assert not extractor.last_debug["entity_binding_recovery"]


def test_structured_v3_materializes_explicit_visible_entity_presence_safely():
    caption = "A red circle is visible."
    entity = _structured_entity(caption, "circle-1", "circle", "object", "red circle")
    color = _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="circle-1", subject="circle",
                              prop="color", value="red", quote="red circle")
    extractor, accepted, _ = _extract_structured(caption, [entity], [color])
    assert any(claim.kind == K_OBJECT and claim.text == "There is a circle." for claim in accepted)
    assert any(claim.kind == K_ATTRIBUTE and claim.text == "The circle is red." for claim in accepted)
    assert extractor.last_debug["entity_presence_materialization"]["original"] == 1

    negative = "There is no cat."
    cat = _structured_entity(negative, "cat-1", "cat", "animal", "cat")
    extractor, accepted, _ = _extract_structured(negative, [cat], [])
    assert not any(claim.kind == K_OBJECT for claim in accepted)

    hidden = _structured_entity(caption, "circle-1", "circle", "object", "red circle")
    hidden["visible_in_image"] = False
    extractor, accepted, _ = _extract_structured(caption, [hidden], [color])
    assert accepted == []


def test_structured_v3_normalizes_adjective_prefixed_entity_heads_and_subjects():
    caption = "The image shows a red circle and a blue square."
    entities = [_structured_entity(caption, "e1", "red circle", "object", "red circle"),
                _structured_entity(caption, "e2", "blue square", "object", "blue square")]
    claims = [
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="e1", subject="red circle",
                          prop="color", value="red", quote="red circle"),
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="e2", subject="blue square",
                          prop="color", value="blue", quote="blue square"),
    ]
    extractor, accepted, _ = _extract_structured(caption, entities, claims)
    attributes = {(claim.subject, claim.value) for claim in accepted if claim.kind == K_ATTRIBUTE}
    assert attributes == {("circle", "red"), ("square", "blue")}
    assert {claim.entity_id for claim in accepted if claim.kind == K_OBJECT} >= {"e1", "e2"}


def test_structured_v3_rejects_literal_enum_union_from_model():
    caption = "A red circle is visible."
    entity = {"entity_id": "e1", "head": "circle", "entity_type": "object",
              "mention_quote": "red circle", "visible_in_image": True}
    claim = {"kind": "object|attribute|action", "entity_id": "e1", "subject": "circle",
             "property_name": "color", "value": "red", "object": "", "object_entity_id": "",
             "polarity": 1, "quantifier": "", "qualifiers": [], "ambiguity_status": "none",
             "quote": "red circle"}
    _, accepted, extractor_tb = _extract_structured(caption, [entity], [claim])
    assert extractor_tb.calls
    assert not any(claim.kind == K_ATTRIBUTE for claim in accepted)
    assert all(claim.kind == K_OBJECT for claim in accepted)


def test_text_extraction_caps_output_by_local_tokenizer_context(monkeypatch):
    from io import BytesIO
    from types import SimpleNamespace
    from src.development_caption import DevelopmentClaimExtractor

    class _Response(BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr("src.development_caption.urllib.request.urlopen",
        lambda request, timeout: _Response(json.dumps({"tokens": list(range(900))}).encode()))
    toolbox = SimpleNamespace(generator=SimpleNamespace(server=SimpleNamespace(
        context_size=2048, base_url="http://127.0.0.1:8094")))
    budget, detail = DevelopmentClaimExtractor._bounded_json_output_tokens("prompt", toolbox, 1500)
    assert budget == 1020
    assert detail["input_token_count"] == 900
    assert detail["chat_template_reserve_tokens"] == 128


def test_text_extraction_fails_closed_when_context_tokenizer_is_unavailable(monkeypatch):
    from types import SimpleNamespace
    from src.development_caption import DevelopmentClaimExtractor

    def _fail(*args, **kwargs):
        raise OSError("tokenizer endpoint unavailable")

    monkeypatch.setattr("src.development_caption.urllib.request.urlopen", _fail)
    toolbox = SimpleNamespace(generator=SimpleNamespace(server=SimpleNamespace(
        context_size=2048, base_url="http://127.0.0.1:8094")))
    budget, detail = DevelopmentClaimExtractor._bounded_json_output_tokens("prompt", toolbox, 1500)
    assert budget == 0 and detail["status"] == "unavailable"


def test_multi_caption_structured_extraction_isolated_per_caption_and_keeps_good_rows():
    caption_a = "A red circle is visible."
    caption_b = "A blue square is visible."

    def payload(caption_id, noun, color):
        quote = f"{color} {noun}"
        return json.dumps({"schema": "tavci-structured-caption-claims-v3", "captions": [{
            "caption_id": caption_id,
            "entities": [{"entity_id": "e1", "head": noun, "entity_type": "object",
                          "mention_quote": quote, "visible_in_image": True}],
            "claims": [{"kind": "attribute", "entity_id": "e1", "subject": noun,
                        "property_name": "color", "value": color, "object": "",
                        "object_entity_id": "", "polarity": 1, "quantifier": "",
                        "qualifiers": [], "ambiguity_status": "none", "quote": quote}]}]})

    tb = _StructuredToolbox([payload("a", "circle", "red"), "not-json"])
    extractor = DevelopmentClaimExtractor()
    result = extractor.extract_captions_with_model({"a": caption_a, "b": caption_b}, tb)
    assert len(tb.calls) == 2
    assert all(call["images"] == [] for call in tb.calls)
    assert any(claim.text == "The circle is red." for claim in result["a"])
    assert result["b"] == []
    assert extractor.last_debug["execution_status"] == "partial"
    assert extractor.last_debug["request_invocations"] == 2
    assert extractor.last_debug["successful_usage_rows"] == 2
    assert "invalid response schema" in extractor.last_debug["rejected_candidates"]["b"][0]["reason"]


def test_structured_extraction_rejects_misattributed_attribute_but_keeps_local_fact():
    caption = "A paper cup is beside a white smartphone."
    entities = [_structured_entity(caption, "cup-1", "cup", "object", "paper cup"),
                _structured_entity(caption, "phone-1", "smartphone", "object", "white smartphone")]
    claims = [
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="phone-1", subject="smartphone",
                          prop="material", value="paper", quote=caption),
        _structured_claim(caption, kind=K_ATTRIBUTE, entity_id="phone-1", subject="smartphone",
                          prop="color", value="white", quote="white smartphone"),
    ]
    extractor, accepted, _ = _extract_structured(caption, entities, claims)
    assert len([claim for claim in accepted if claim.kind == K_ATTRIBUTE]) == 1
    assert next(claim for claim in accepted if claim.kind == K_ATTRIBUTE).value == "white"
    rejected = extractor.last_debug["rejected_candidates"]["original"]
    assert any("value-to-entity/property attachment" in row["reason"] for row in rejected)


def test_structured_extraction_rejects_gaze_target_as_visible_object_and_unknown_entity_type():
    caption = "The character is looking at the camera."
    entities = [_structured_entity(caption, "camera-1", "camera", "object", "the camera")]
    claim = _structured_claim(caption, kind=K_OBJECT, entity_id="camera-1", subject="camera",
                              value="camera", quote="the camera")
    extractor, accepted, _ = _extract_structured(caption, entities, [claim])
    assert not accepted
    assert "gaze target" in extractor.last_debug["rejected_candidates"]["original"][0]["reason"]

    bad_type = [_structured_entity(caption, "camera-1", "camera", "imaginary_device", "the camera")]
    extractor, accepted, _ = _extract_structured(caption, bad_type, [claim])
    assert not accepted
    assert extractor.last_debug["rejected_candidates"]["original"]


def test_structured_extraction_pronoun_uses_unique_type_compatible_antecedent():
    caption = "A cat is sleeping. It is hiding."
    entities = [_structured_entity(caption, "cat-1", "cat", "animal", "A cat")]
    claim = _structured_claim(caption, kind=K_ACTION, entity_id="cat-1", subject="cat",
                              value="hide", quote="It is hiding")
    _, accepted, _ = _extract_structured(caption, entities, [claim])
    assert any(claim.kind == K_ACTION and claim.text == "The cat is hiding." for claim in accepted)

    ambiguous = caption.replace("A cat is sleeping.", "A cat is beside a couch.")
    entities = [_structured_entity(ambiguous, "cat-1", "cat", "animal", "A cat"),
                _structured_entity(ambiguous, "couch-1", "couch", "object", "a couch")]
    claim = _structured_claim(ambiguous, kind=K_ACTION, entity_id="cat-1", subject="cat",
                              value="hide", quote="It is hiding")
    extractor, accepted, _ = _extract_structured(ambiguous, entities, [claim])
    assert not any(row.kind == K_ACTION for row in accepted)
    assert "antecedent is not unique" in extractor.last_debug["rejected_candidates"]["original"][0]["reason"]


def test_structured_extraction_invalid_output_abstains_without_legacy_fallback():
    extractor = DevelopmentClaimExtractor()
    tb = _StructuredToolbox("not-json")
    result = extractor.extract_captions_with_model({"original": "There is a red square."}, tb)
    assert result == {"original": []}
    assert extractor.last_debug["execution_status"] == "invalid_response_schema"
    assert extractor.last_debug["fallback"] == "abstain"
    assert extractor.last_debug["model_call_count"] == 1


def test_semantic_conflict_grouping_keeps_distinct_rectangles_and_rejects_whole_scope_conflict():
    red_rect = Claim("r1", "a red rectangle", K_OBJECT, "rectangle", "rectangle",
                     entity_id="rectangle-1")
    blue_rect = Claim("b1", "a blue rectangle", K_OBJECT, "rectangle", "rectangle",
                      entity_id="rectangle-2")
    red = Claim("red", "rectangle-1 is red", K_ATTRIBUTE, "rectangle", "red",
                entity_id="rectangle-1", property_name="color", qualifiers=("whole_object",))
    blue = Claim("blue", "rectangle-2 is blue", K_ATTRIBUTE, "rectangle", "blue",
                 entity_id="rectangle-2", property_name="color", qualifiers=("whole_object",))
    result = reconstruct_caption("Draft", "original", {"original": _outcome("Draft", [
        _verdict(red_rect), _verdict(red), _verdict(blue_rect), _verdict(blue)])})
    assert "red rectangle" in result.text and "blue rectangle" in result.text
    assert not result.content_plan["unresolved"]

    blue_same = Claim("blue-same", "rectangle-1 is blue", K_ATTRIBUTE, "rectangle", "blue",
                      entity_id="rectangle-1", property_name="color", qualifiers=("whole_object",))
    conflict = reconstruct_caption("Draft", "original", {"original": _outcome("Draft", [
        _verdict(red_rect), _verdict(red), _verdict(blue_same)])})
    assert conflict.content_plan["unresolved"]
    assert "red" not in conflict.text and "blue" not in conflict.text


def test_research_default_and_nonself_configs_keep_legacy_application_parser():
    from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
    from src.ui_helpers import demo_toolbox

    assert isinstance(UnderstandingPipeline(demo_toolbox(), UnderstandingConfig()).extractor, ClaimExtractor)
    assert isinstance(UnderstandingPipeline(demo_toolbox(), UnderstandingConfig(
        verification_strategy="cross_model", development_caption_reconstruction=True)).extractor, ClaimExtractor)
