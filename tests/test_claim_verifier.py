"""Claim extraction, evidence aggregation and verification (all model calls are SCRIPTED test doubles)."""
import hashlib
import json
import re
from pathlib import Path
import pytest
from PIL import Image, ImageDraw

from src.claim_verifier import (Q_OBJECTS_GLOBAL, TARGET_INSPECTION_BATCH_PROMPT_VERSION, ClaimExtractor, ClaimVerifier, InspectionContext, Priors, VerifierConfig, aggregate, assert_blind,
                                build_ledger, decide, parse_count, usable_claims)
from src.stubs import ScriptedGrounder, ScriptedOCR, ScriptedVLM
from src.toolbox import Toolbox
from src.usage import UsageTracker
from src.vision_types import (BBox, Claim, Detection, Evidence, K_ACTION, K_ATTRIBUTE, K_COUNT, K_OBJECT, K_RELATION, K_SCENE, K_TEXT, PARTIAL,
                              SUPPORTED, UNCERTAIN, UNSUPPORTED, TARGET_OPERATION_V3_FIELDS,
                              VLMResponse, target_operation_sha256)
from src.vision_models import VisionLanguageModel


@pytest.fixture
def scene():
    img = Image.new("RGB", (400, 300), (90, 140, 90))
    d = ImageDraw.Draw(img)
    d.rectangle([40, 120, 180, 220], fill=(200, 30, 30))      # a red "car"
    d.rectangle([250, 140, 330, 230], fill=(60, 60, 200))     # a blue "box"
    return img


CAR = BBox(40, 120, 181, 221)
BOX = BBox(250, 140, 331, 231)


def tb(verifier=None, usage=None):
    gen = ScriptedVLM("gen", "genfam")
    return Toolbox(generator=gen, verifier=verifier, usage=usage or UsageTracker())


def ctx_for(img, dets=(), ocr=None):
    return InspectionContext(img, list(dets), grounder_ran=bool(dets), ocr=ocr, ocr_ran=ocr is not None)


class _LocalBatchVerifier(VisionLanguageModel):
    """Non-simulated scripted local adapter; records exactly what the verifier receives."""
    provider = "llama.cpp-local"
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    family = "qwen"
    local = True
    remote = False
    simulated = False
    capabilities = frozenset({"caption", "vqa", "json"})

    def __init__(self, *, omit_last=False, blank_evidence=False):
        self.calls = []
        self.omit_last = omit_last
        self.blank_evidence = blank_evidence
        self.echo_evidence = False
        self.revision = "test-rev"
        self.checkpoint_identity = {"model_id": self.model_id, "revision": self.revision}

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature):
        self.calls.append({"images": list(images), "prompt": prompt, "json_mode": json_mode,
                           "temperature": temperature, "max_tokens": max_tokens})
        payload_text = prompt.split("Claims JSON:\n", 1)[1]
        request_rows = json.loads(payload_text)
        rows = []
        for request in request_rows[:-1] if self.omit_last else request_rows:
            rows.append({"request_id": request["request_id"], "verdict": "supported",
                         "visible_evidence": (request["claim"] if self.echo_evidence else "visible fixture detail")
                         if not self.blank_evidence else "  ",
                         "reason_for_uncertainty": "", "entity_scope_ambiguity": "",
                         "confidence": 0.7, "region_xyxy": None})
        return VLMResponse(json.dumps({"assessments": rows}), self.model_id, self.provider,
                            latency_ms=3.0, input_tokens=25, output_tokens=15, simulated=False,
                            remote=False, family=self.family)


# ------------------------------------------------------------------ extraction
def test_extraction_basic():
    cl = ClaimExtractor().extract("A brown dog is running on the grass.")
    kinds = {(c.kind, c.subject, c.value, c.object) for c in cl}
    assert ("object", "dog", "dog", "") in kinds
    assert ("attribute", "dog", "brown", "") in kinds
    assert ("action", "dog", "run", "") in kinds
    assert ("relation", "dog", "on", "grass") in kinds


def test_extraction_count_text_scene_subject():
    cl = ClaimExtractor().extract('Two men standing next to a red car. A man in a blue shirt riding a bike on the beach. A sign that says "STOP".')
    s = {(c.kind, c.subject, c.value) for c in cl}
    assert ("count", "man", "2") in s and ("text", "text", "STOP") in s and ("scene", "scene", "beach") in s
    assert ("action", "man", "ride") in s            # action belongs to the man, not the shirt
    assert ("relation", "man", "next to") in {(c.kind, c.subject, c.value) for c in cl}
    assert not any(c.value == "stop" for c in cl if c.kind == "object")   # quoted text is not an object


def test_extraction_is_traceable_and_stable():
    cap = "A cat sleeping on a sofa."
    a, b = ClaimExtractor().extract(cap), ClaimExtractor().extract(cap)
    assert [c.to_dict() for c in a] == [c.to_dict() for c in b]
    words = set(cap.lower().replace(".", "").split())
    assert all(c.subject == "" or c.subject in words or c.subject + "s" in words or c.subject in {"cat", "sofa", "person", "text"} for c in a)


def test_claim_extraction_regression_corpus():
    corpus = json.loads((Path(__file__).parent / "data" / "claim_extraction_regression.json").read_text(encoding="utf-8"))
    for row in corpus:
        extractor = ClaimExtractor()
        claims = extractor.extract(row["caption"], candidate=row["category"])
        keys = {(c.kind, c.subject, c.value, c.object, c.polarity) for c in claims}
        for expected in row.get("must_contain", []):
            assert any(tuple(item[:len(expected)]) == tuple(expected) for item in keys), (row["category"], expected, keys)
        for forbidden in row.get("must_not_contain", []):
            assert not any(tuple(item[:len(forbidden)]) == tuple(forbidden) for item in keys), (row["category"], forbidden, keys)
        assert all(c.source_caption == row["caption"] and c.candidate == row["category"] for c in claims)
        assert extractor.last_debug["caption"] == row["caption"]
        assert extractor.last_debug["raw_extraction"]


PHASE20_ORIGINAL_CAPTION = (
    "The image depicts an anime-style character with dark hair and glowing blue eyes, wielding a sword with a glowing blade. "
    "The character is wearing a dark outfit with light accents and has a determined expression. The background is dark with "
    "shades of purple and blue, creating a dramatic and intense atmosphere."
)
PHASE20_DENOISED_CAPTION = (
    "The image depicts an anime-style character with dark, flowing hair and glowing blue eyes. The character is holding a sword "
    "with a glowing blade, suggesting a magical or supernatural element. The background is dark and moody, with hints of purple "
    "and blue hues, adding to the dramatic atmosphere."
)


def test_phase20_original_and_denoised_captions_keep_visual_claims_and_flag_interpretation():
    original_parser = ClaimExtractor()
    original = original_parser.extract(PHASE20_ORIGINAL_CAPTION)
    denoised_parser = ClaimExtractor()
    denoised = denoised_parser.extract(PHASE20_DENOISED_CAPTION)
    original_claims = {(c.kind, c.subject, c.value, c.object) for c in original}
    denoised_claims = {(c.kind, c.subject, c.value, c.object) for c in denoised}

    assert (K_ATTRIBUTE, "hair", "dark", "") in original_claims
    assert (K_ATTRIBUTE, "hair", "dark", "") in denoised_claims
    assert (K_ATTRIBUTE, "hair", "flowing", "") in denoised_claims
    assert (K_ATTRIBUTE, "eye", "blue", "") in denoised_claims
    assert (K_ATTRIBUTE, "background", "purple", "") in denoised_claims
    assert (K_ACTION, "character", "hold", "sword") in denoised_claims
    assert not any(c.kind == K_ATTRIBUTE and c.subject == "character" and c.value == "dark" for c in denoised)

    interpretive = denoised_parser.last_debug["interpretive_candidates"]
    assert any("magical or supernatural" in row["source_text"] for row in interpretive)
    assert not any("magical" in c.text.casefold() or "supernatural" in c.text.casefold() for c in denoised)
    assert original_parser.last_debug["parser"] == "shallow-grammar-v8-visual-candidate"


def test_phase20_parser_rejects_reported_malformed_fragments_but_keeps_nearby_attributes():
    captions = [PHASE20_ORIGINAL_CAPTION, PHASE20_DENOISED_CAPTION,
                "A moody scene with hints of purple and blue hues, adding to the dramatic atmosphere."]
    malformed = {"there is a moody", "there are hints", "the hint is purple", "there are hues",
                 "the hue is adding", "the hue is adding the atmosphere", "there is a dramatic"}
    for caption in captions:
        parser = ClaimExtractor()
        claims = parser.extract(caption)
        assert not malformed.intersection({claim.text.casefold() for claim in claims})
        assert not any(claim.kind == K_OBJECT and claim.subject in {"moody", "hint", "hue", "dramatic"}
                       for claim in claims)
        rejected = " ".join(str(row.get("fragment", "")).casefold()
                            for row in parser.last_debug.get("rejected_fragments", []))
        assert any(term in rejected for term in ("moody", "hint", "hue", "dramatic"))


def test_phase20_parser_keeps_legacy_v7_available_without_relabeling_it():
    from src.claim_verifier import LEGACY_CLAIM_PARSER_VERSION
    parser = ClaimExtractor(parser_version=LEGACY_CLAIM_PARSER_VERSION)
    claims = parser.extract(PHASE20_DENOISED_CAPTION)
    assert parser.last_debug["parser"] == LEGACY_CLAIM_PARSER_VERSION
    assert any(claim.text == "there is a moody" for claim in claims)


def test_target_inspection_preflight_requires_an_explicit_json_capable_local_verifier():
    no_verifier = ClaimVerifier(tb(verifier=None)).target_inspection_preflight()
    assert no_verifier["configured"] is False
    assert no_verifier["eligible_by_declared_capabilities"] is False
    assert "no explicit verifier configured" in no_verifier["reasons"]

    same_family = ScriptedVLM("qwen-scripted", "qwen")
    same_family.local = True
    same_family_toolbox = Toolbox(generator=ScriptedVLM("qwen-generator", "qwen"),
                                  verifier=same_family, usage=UsageTracker())
    configured = ClaimVerifier(same_family_toolbox).target_inspection_preflight()
    assert configured["eligible_by_declared_capabilities"] is True
    assert configured["same_family_as_generator"] is True
    assert configured["independent_verifier"] is False
    assert configured["runtime_health_verified"] is False


def test_target_inspection_rejects_verifier_without_structured_json_capability():
    verifier = ScriptedVLM("qwen-scripted", "qwen", default='{"verdict":"supported","visible_evidence":"x","limitations":""}')
    verifier.capabilities = frozenset({"vqa"})
    tracker = UsageTracker()
    image = Image.new("RGB", (24, 18), "red")
    claim = Claim("c1", "there is a car", K_OBJECT, "car", "car")
    result = ClaimVerifier(Toolbox(generator=ScriptedVLM("qwen-gen", "qwen"), verifier=verifier,
                                   usage=tracker)).inspect_target(claim, ctx_for(image), condition_id="E",
                                                                  run_uuid="611c7233-9c80-422a-9f31-c885416ec64e")
    assert result["status"] == "verifier_configuration_invalid"
    assert result["target_specific_request_invoked"] is False
    assert tracker.n_calls == 0


def test_uploaded_enhancement_caption_fixture_has_no_suffix_truncation_or_malformed_claims():
    data = json.loads((Path(__file__).parent / "data" / "enhancement_selection_regression.json").read_text(encoding="utf-8"))
    for caption in (data["original_caption"], data["selected_caption"]):
        claims = ClaimExtractor().extract(caption, candidate=data["selected"])
        texts = [c.text.casefold() for c in claims]
        for malformed in data["malformed_claim_examples"]:
            fragment = malformed.casefold()
            pattern = re.escape(fragment) + r"(?![a-z])"
            assert not any(re.search(pattern, text) for text in texts), (fragment, texts)
        assert all("featur" not in text or "featuring" in text for text in texts)
        assert any(c.kind == K_TEXT and "Then is it you?" in c.value for c in claims)
    assert any("is looking" in c.text.casefold() for c in ClaimExtractor().extract(data["original_caption"]))


def test_surface_forms_are_readable_and_unrecoverable_fragments_are_skipped():
    from src.text_matching import lemma
    assert {word: lemma(word) for word in ("featuring", "surprised", "raised", "running", "lifted")} == {
        "featuring": "feature", "surprised": "surprise", "raised": "raise", "running": "run", "lifted": "lift"}
    claims = ClaimExtractor().extract(
        'The strip is featuring four characters. There is a characters. There is a surprised. '
        'There is a lifted. The person is looking surprised. The person raised a hand. '
        'A sign says "Nope! It\'s not me!"')
    texts = [c.text.casefold() for c in claims]
    assert "there are characters" in texts
    assert any("is looking" in text for text in texts)
    assert any("raised" in text for text in texts)
    assert not any("featur" in text and "featuring" not in text for text in texts)
    assert not any("rais" in text and "raised" not in text for text in texts)
    assert not any("there is a surprised" in text or "there is a lifted" in text for text in texts)
    assert not any("the person is a" in text for text in texts)


def test_extraction_preserves_action_object_and_local_negation():
    claims = ClaimExtractor().extract("A person is not holding a phone.")
    action = next(c for c in claims if c.kind == "action")
    assert (action.subject, action.value, action.object, action.polarity) == ("person", "hold", "phone", -1)
    assert next(c for c in claims if c.kind == "object" and c.subject == "phone").polarity == 1


def test_qwen_run_glowing_adjectives_attach_to_their_noun_and_keep_raw_caption():
    caption = "The image depicts an animated character with long, dark hair and glowing blue eyes."
    extractor = ClaimExtractor()
    claims = extractor.extract(caption)
    attributes = {(c.subject, c.value) for c in claims if c.kind == K_ATTRIBUTE}
    assert {("hair", "long"), ("hair", "dark"), ("eye", "blue"), ("eye", "glowing")} <= attributes
    assert ("hair", "glowing") not in attributes
    assert all(c.source_caption == caption for c in claims)
    assert extractor.last_debug["caption"] == caption


def test_qwen_run_holding_pronoun_and_hedged_object_identity_do_not_make_spatial_relation():
    caption = "The character is holding a glowing object in front of them, which appears to be a sword."
    claims = ClaimExtractor().extract(caption)
    assert any(c.kind == K_ACTION and c.subject == "character" and c.value == "hold" and c.object == "object" for c in claims)
    assert any(c.kind == K_ATTRIBUTE and c.subject == "object" and c.value == "glowing" for c in claims)
    assert any(c.kind == K_OBJECT and c.subject == "object" and c.value == "sword" and "appears to be" in c.text for c in claims)
    assert not any(c.kind == K_RELATION and c.subject == "object" and c.value == "in front of" and c.object == "sword" for c in claims)
    assert all(c.source_caption == caption for c in claims)


def test_suggestive_scene_clause_is_preserved_but_not_parsed_as_pseudo_objects_or_actions():
    caption = "The background is dark, suggesting a nighttime or dimly lit setting."
    extractor = ClaimExtractor()
    claims = extractor.extract(caption)
    assert any(c.kind == K_ATTRIBUTE and c.subject == "background" and c.value == "dark" for c in claims)
    assert not any(c.kind == K_SCENE and "nighttime" in c.value for c in claims)
    assert not any(c.kind == K_OBJECT and c.subject in {"nighttime", "setting"} for c in claims)
    assert extractor.last_debug["caption"] == caption
    assert all("nighttime is setting" not in row["text"] and "lit is setting" not in row["text"]
               for row in extractor.last_debug["raw_extraction"])


def test_qwen_run_clenched_hands_do_not_receive_glowing_from_a_separate_object():
    caption = "The character's hands are clenched into fists, and there is a glowing purple object in front of them."
    claims = ClaimExtractor().extract(caption)
    attributes = {(c.subject, c.value) for c in claims if c.kind == K_ATTRIBUTE}
    assert ("hand", "clenched") in attributes
    assert ("object", "glowing") in attributes and ("object", "purple") in attributes
    assert ("fist", "glowing") not in attributes and ("hand", "glowing") not in attributes
    assert not any(c.kind == K_RELATION and c.object == "object" and c.value == "in front of" for c in claims)


def test_model_extraction_drops_untraceable_claims():
    gen = ScriptedVLM("gen", "genfam", rules=[(r"Split this", '[{"kind":"object","subject":"dog","value":"dog","quote":"a dog"},'
                                                       '{"kind":"object","subject":"unicorn","value":"unicorn","quote":"a unicorn"}]')])
    cl = ClaimExtractor().extract_with_model("A dog sits.", Toolbox(generator=gen), "original")
    assert [c.value for c in cl] == ["dog"]


def test_parse_count():
    assert parse_count("3") == 3 and parse_count("two dogs") == 2 and parse_count("none") == 0 and parse_count("many") is None


# ------------------------------------------------------------------ blindness
def test_assert_blind_rejects_leaking_question():
    c = Claim("c1", "x", K_OBJECT, "sword", "sword")
    with pytest.raises(ValueError):
        assert_blind("Is this a sword?", c)
    assert_blind("What is the main object in this image?", c)
    person = Claim("c2", "x", K_OBJECT, "person", "person")
    assert_blind(Q_OBJECTS_GLOBAL, person)


def test_person_claim_can_run_the_global_blind_probe(scene):
    ver = ScriptedVLM("qwen-test", "qwen", default="a person")
    person = Claim("person", "a person", K_OBJECT, "person", "person")
    ClaimVerifier(tb(ver)).verify([person], ctx_for(scene))
    assert any("What can be seen" in question for question, _ in ver.calls)


# ------------------------------------------------------------------ aggregation
def E(fam, d, s, indep=True):
    return Evidence(fam, "x", d, s, "", independent=indep)


def test_aggregate_same_family_counts_once_and_not_voting():
    s, c, ok = aggregate([E("vlm:qwen", 1, 0.45), E("vlm:qwen", 1, 0.45), E("vlm:qwen", 1, 0.45)])
    assert ok and s == pytest.approx(0.45)                        # three Qwen answers are ONE witness
    s2, _, _ = aggregate([E("vlm:qwen", 1, 0.45), E("detector", 1, 0.5)])
    assert s2 == pytest.approx(1 - 0.55 * 0.5)                    # independent families combine (noisy-OR)


def test_aggregate_ignores_non_independent_evidence():
    s, c, ok = aggregate([E("vlm:genfam", 1, 0.9, indep=False)])
    assert (s, c, ok) == (0.0, 0.0, False)
    assert decide(s, c, ok, VerifierConfig()) == UNCERTAIN


def test_aggregate_family_net_and_contradiction():
    s, c, _ = aggregate([E("vlm:a", 1, 0.45), E("vlm:a", -1, 0.40)])
    assert s == pytest.approx(0.05) and c == 0.0                  # within a family: strongest for minus strongest against
    s, c, _ = aggregate([E("detector", -1, 0.5), E("clip", 1, 0.25)])
    assert c > s and decide(s, c, True, VerifierConfig()) == UNSUPPORTED


def test_single_vlm_probe_is_not_enough_for_supported():
    s, c, ok = aggregate([E("vlm:qwen", 1, 0.45)])
    assert decide(s, c, ok, VerifierConfig()) == PARTIAL


# ------------------------------------------------------------------ verification
def test_object_supported_by_two_independent_families(scene):
    ver = ScriptedVLM("qwen-test", "qwen", rules=[(r"main object in this image\?", "a red car"), (r"What can be seen", "car, grass")])
    t = tb(ver)
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "owlv2", True, "detector:owlv2")])
    v = ClaimVerifier(t).verify([Claim("c1", "car", K_OBJECT, "car", "car", importance="high")], ctx)[0]
    assert v.status == SUPPORTED and v.verified
    assert CAR in v.regions()                                      # real box from the detector, not invented
    assert all(e.simulated for e in v.evidence if e.kind != "generator_self")


def test_hallucinated_object_is_never_supported(scene):
    ver = ScriptedVLM("qwen-test", "qwen", rules=[(r"main object in this image\?", "a red car"), (r"What can be seen", "car, grass")])
    t = tb(ver)
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "owlv2", True, "detector:owlv2")])
    v = ClaimVerifier(t).verify([Claim("c1", "sword", K_OBJECT, "sword", "sword", importance="high")], ctx)[0]
    assert v.status in (UNCERTAIN, UNSUPPORTED) and v.status != SUPPORTED
    assert v.regions() == []


def test_no_independent_model_means_unverified(scene):
    same_family = ScriptedVLM("gen-b", "genfam", default="a car")
    t = tb(same_family)
    v = ClaimVerifier(t).verify([Claim("c1", "car", K_OBJECT, "car", "car")], ctx_for(scene))[0]
    assert v.status == UNCERTAIN and v.verified is False
    assert any(not e.independent for e in v.evidence)              # kept for transparency, never counted


def test_probes_are_blind(scene):
    ver = ScriptedVLM("qwen-test", "qwen", default="a red car")
    t = tb(ver)
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "owlv2", True, "detector:owlv2")])
    ClaimVerifier(t).verify([Claim("c1", "car", K_OBJECT, "car", "car"),
                             Claim("c2", "car is red", K_ATTRIBUTE, "car", "red")], ctx)
    for q, _ in ver.calls:
        assert "car" not in q.lower().replace("scar", "") or "distinct" in q.lower(), q   # object claims: value never leaked
        assert "red" not in q.lower()                                                    # attribute value never leaked


def test_colour_pixel_evidence_is_model_free(scene):
    t = tb(None)                                                   # no verifier at all
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "owlv2", True, "detector:owlv2")])
    vs = ClaimVerifier(t).verify([Claim("car", "there is a car", K_OBJECT, "car", "car"),
                                  Claim("c1", "red car", K_ATTRIBUTE, "car", "red"),
                                  Claim("c2", "green car", K_ATTRIBUTE, "car", "green")], ctx)
    assert vs[1].verified and vs[1].support > 0 and any(e.family == "pixel" and e.direction > 0 for e in vs[1].evidence)
    assert vs[2].contradiction > 0 and vs[2].status == UNSUPPORTED


def test_relation_from_geometry(scene):
    t = tb(None)
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "o", True, "detector:o"), Detection("box", BOX, 0.6, "o", True, "detector:o")])
    ok = ClaimVerifier(t).verify([Claim("car", "there is a car", K_OBJECT, "car", "car"),
                                  Claim("box", "there is a box", K_OBJECT, "box", "box"),
                                  Claim("c1", "", K_RELATION, "car", "left of", "box")], ctx)[2]
    bad = ClaimVerifier(t).verify([Claim("car", "there is a car", K_OBJECT, "car", "car"),
                                   Claim("box", "there is a box", K_OBJECT, "box", "box"),
                                   Claim("c1", "", K_RELATION, "car", "right of", "box")], ctx)[2]
    assert ok.status != UNSUPPORTED and ok.support > 0
    assert bad.status == UNSUPPORTED


def test_text_claim_uses_ocr(scene):
    ocr = ScriptedOCR([("STOP", BBox(10, 10, 60, 30))])
    t = tb(None)
    ctx = ctx_for(scene, ocr=ocr.read(scene))
    ok = ClaimVerifier(t).verify([Claim("c1", "", K_TEXT, "text", "STOP")], ctx)[0]
    miss = ClaimVerifier(t).verify([Claim("c1", "", K_TEXT, "text", "YIELD")], ctx)[0]
    assert ok.status == SUPPORTED and BBox(10, 10, 60, 30) in ok.regions()
    assert miss.status == UNSUPPORTED


def test_broadening_instead_of_overclaiming(scene):
    ver = ScriptedVLM("qwen-test", "qwen", rules=[(r"main object in this image\?", "a sword"), (r"could the main object", "sword, knife"),
                                                  (r"What can be seen", "sword")])
    t = tb(ver)
    ctx = ctx_for(scene, [Detection("sword", BOX, 0.5, "o", True, "detector:o")])
    v = ClaimVerifier(t).verify([Claim("c1", "katana", K_OBJECT, "katana", "katana", importance="high")], ctx)[0]
    assert v.status in (PARTIAL, SUPPORTED) and v.broadened_to in ("sword", "blade")


def test_dependent_claim_follows_its_subject(scene):
    ver = ScriptedVLM("qwen-test", "qwen", rules=[(r"What can be seen", "car"), (r"main object in this image\?", "a car")])
    t = tb(ver)
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "o", True, "detector:o")])
    cl = [Claim("c1", "dog", K_OBJECT, "dog", "dog"), Claim("c2", "brown dog", K_ATTRIBUTE, "dog", "brown")]
    vs = ClaimVerifier(t, VerifierConfig()).verify(cl, ctx)
    assert vs[1].status in (UNCERTAIN, UNSUPPORTED)                # cannot be supported if its subject is not


def test_budget_exhaustion_degrades_gracefully(scene):
    ver = ScriptedVLM("qwen-test", "qwen", default="a car")
    t = tb(ver, UsageTracker(max_calls=1))
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "o", True, "detector:o")])
    vs = ClaimVerifier(t).verify([Claim("c1", "car", K_OBJECT, "car", "car"), Claim("c2", "box", K_OBJECT, "box", "box")], ctx)
    assert t.usage.n_calls <= 1 and any("budget" in n for n in t.notes)
    assert all(v.status != SUPPORTED or v.verified for v in vs)


def test_ledger_flags_simulation_and_uncalibrated(scene):
    ver = ScriptedVLM("qwen-test", "qwen", default="a car")
    ctx = ctx_for(scene, [Detection("car", CAR, 0.6, "o", True, "detector:o")])
    vs = ClaimVerifier(tb(ver)).verify([Claim("c1", "car", K_OBJECT, "car", "car")], ctx)
    led = build_ledger(vs)
    assert led["simulated"] is True and "uncalibrated" in led["note"]
    assert led["n_claims"] == 1 and set(led["counts"]) == {SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED}
    assert all(v.status in (SUPPORTED, PARTIAL) for v in usable_claims(vs))


def test_claim_extractor_unicode_quoted_text_is_preserved():
    claims = ClaimExtractor().extract('A sign says "\u4f60\u597d\u4e16\u754c" and another says "\u201c\u0645\u0631\u062d\u0628\u0627\u201d".')
    text_values = [c.value for c in claims if c.kind == "text"]
    assert "\u4f60\u597d\u4e16\u754c" in text_values
    assert "\u0645\u0631\u062d\u0628\u0627" in text_values


def test_claim_extractor_does_not_make_adverbs_objects_or_eyes_actors():
    claims = ClaimExtractor().extract(
        'An animated image of a man with long black hair and purple eyes is sitting at a desk with a sign that says "\u795d\u798f" in Chinese.' 
    )
    objects = [c.subject for c in claims if c.kind == "object"]
    actions = [c for c in claims if c.kind == "action"]
    assert "animated" not in objects
    assert all(c.subject != "eye" for c in actions)
    assert any(c.subject == "man" and c.value == "sit" for c in actions)
    assert not any(c.kind == "relation" and c.value == "sit" and c.object == "desk" for c in claims)
    assert any(c.kind == "text" and c.value == "\u795d\u798f" for c in claims)


def test_claim_extractor_passive_holding_uses_agent_as_actor():
    claims = ClaimExtractor().extract("A sword is held horizontally by a long-haired character.")
    assert not any(c.subject == "horizontally" for c in claims)
    action = next(c for c in claims if c.kind == "action" and c.subject == "character" and c.value == "hold")
    assert action.object == "sword"
    assert not any(c.kind == "relation" and c.text == action.text for c in claims)


def test_phase9_claim_parser_rejects_malformed_fragments_and_keeps_valid_neighbors():
    from src.claim_verifier import CLAIM_PARSER_VERSION
    from src.text_matching import lemma
    caption = ('The image shows a classic red sports car with the number "5" prominently displayed on its hood. '
               'The car is parked indoors, likely in a museum or exhibition, as indicated by the background featuring '
               'informational displays and other vehicles. The car\'s design suggests it is from the mid-20th century.')
    extractor = ClaimExtractor()
    claims = extractor.extract(caption, candidate="original")
    repeated = ClaimExtractor().extract(caption, candidate="original")
    text = [claim.text.casefold() for claim in claims]
    assert lemma("indicated") == "indicate"
    assert all("indicat" not in claim.subject.casefold() and "indicat" not in claim.object.casefold()
               for claim in claims)
    for malformed in ("there is a parked indoors likely", "the likely is parked", "there is an indicated",
                      "there is an informational", "the indicat is background", "the indicat is by",
                      "there is a car's design"):
        assert not any(malformed in value for value in text), (malformed, text)
    malformed_fragments = (
        "There is a parked indoors likely.", "The likely is parked.", "There is an indicated.",
        "There is an informational.", "The indicat is background.", "The indicat is by the informational.",
        "The indicat is by the rope.", "The indicat is by the vehicle.", "There is a car's design.",
    )
    expected_reasons = ("locative phrase", "hedged/speculative clause", "no recoverable noun head",
                        "no recoverable noun head", "no recoverable noun head", "truncated predicate",
                        "incomplete or non-entity endpoint", "incomplete or non-entity endpoint",
                        "possessive design phrase")
    malformed_emissions = ("there is a parked indoors likely", "the likely is parked",
                           "there is an indicated", "there is an informational",
                           "the indicat is background", "the indicat is by the informational",
                           "the indicat is by the rope", "the indicat is by the vehicle",
                           "there is a car's design")
    for fragment, expected_reason in zip(malformed_fragments, expected_reasons):
        fragment_extractor = ClaimExtractor()
        extracted = fragment_extractor.extract(fragment)
        rows = fragment_extractor.last_debug["rejected_fragments"]
        row = next((item for item in rows if expected_reason in item["reason"].casefold()), None)
        assert row is not None, (fragment, rows)
        start, end = row["source_span"]
        assert fragment[start:end] == row["source_text"]
        assert row["reason"] and row["parser_version"] == CLAIM_PARSER_VERSION
        assert not any(value.casefold() in {claim.text.casefold() for claim in extracted}
                       for value in malformed_emissions), fragment
    assert any(claim.kind == K_OBJECT and claim.subject == "car" for claim in claims)
    assert any(claim.kind == K_ATTRIBUTE and claim.subject == "car" and claim.value == "red" for claim in claims)
    assert any(claim.kind == K_OBJECT and claim.value == "number 5" for claim in claims)
    assert any(claim.kind == K_RELATION and claim.subject == "number 5" and claim.value == "displayed on" and claim.object == "hood"
               for claim in claims)
    number_object = next(claim for claim in claims if claim.kind == K_OBJECT and claim.value == "number 5")
    number_relation = next(claim for claim in claims if claim.kind == K_RELATION and claim.subject == "number 5")
    assert number_object.text != number_relation.text
    assert any(claim.kind == K_SCENE and claim.value == "indoors" for claim in claims)
    assert any(claim.kind == K_OBJECT and claim.subject == "display" for claim in claims)
    assert any(claim.kind == K_ATTRIBUTE and claim.property_name == "category" and claim.value == "informational"
               for claim in claims)
    assert any(claim.kind == K_OBJECT and claim.subject == "vehicle" for claim in claims)
    assert all(claim.source_caption == caption for claim in claims)
    assert [claim.assertion_key for claim in claims] == [claim.assertion_key for claim in repeated]
    debug = extractor.last_debug
    assert debug["caption"] == caption and debug["parser"] == CLAIM_PARSER_VERSION
    diagnostics = debug["rejected_fragments"]
    indicated = next(row for row in diagnostics if row["candidate_type"] == "subordinate_connector")
    assert indicated["source_text"].casefold() == "as indicated by"
    assert indicated["source_caption_id"] and indicated["source_view_id"] == "original"
    assert indicated["source_span"] and indicated["parser_version"] == CLAIM_PARSER_VERSION
    transformed_caption = ("The image shows a red vintage sports car with the number 5 prominently displayed on its hood. "
                          "The car is parked indoors, likely in a museum, as indicated by red ropes and the background "
                          "featuring a large poster or artwork.")
    transformed = ClaimExtractor().extract(transformed_caption, candidate="denoised")
    assert any(claim.kind == K_OBJECT and "ropes" in claim.text for claim in transformed)
    assert any(claim.kind == K_ATTRIBUTE and claim.subject == "rope" and claim.value == "red" for claim in transformed)
    assert any(claim.kind == K_OBJECT and claim.subject == "artwork" for claim in transformed)
    assert any(claim.kind == K_ATTRIBUTE and claim.property_name == "category" and claim.value == "poster"
               for claim in transformed)
    assert any(claim.kind == K_ATTRIBUTE and claim.subject == "artwork" and claim.value == "large" for claim in transformed)


def _target_reply(verdict="uncertain", visible="a red car is visible", limitations="some details are unclear"):
    import json
    return json.dumps({"verdict": verdict, "visible_evidence": visible, "limitations": limitations})


def test_target_inspection_bypasses_baseline_cache_and_is_distinct_per_condition(scene):
    model = ScriptedVLM("qwen-test", "qwen", rules=[
        (r"What can be seen", "a car, a box"),
        (r"You are assessing one visual claim", _target_reply("supported", "The red car is parked on green grass.")),
    ])
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker(max_calls=8))
    context = ctx_for(scene)
    claim = Claim("stable-car", "there is a red car", K_OBJECT, "car", "car", source_caption="a red car")
    verifier = ClaimVerifier(toolbox)
    verifier.verify([claim], context)
    baseline_calls = toolbox.usage.n_calls
    run_a = "11111111-1111-4111-8111-111111111111"
    first = verifier.inspect_target(claim, context, condition_id="E", run_uuid=run_a)
    second = verifier.inspect_target(claim, context, condition_id="F", run_uuid=run_a)
    third = verifier.inspect_target(claim, context, condition_id="G", run_uuid=run_a)
    other_run_same_condition = verifier.inspect_target(
        claim, context, condition_id="E", run_uuid="22222222-2222-4222-8222-222222222222")
    assert toolbox.usage.n_calls == baseline_calls + 4
    assert first["inspection_completed"] and second["inspection_completed"] and third["inspection_completed"]
    assert first["cache_hit"] is False and first["reused_background_evidence"] is False
    assert all(row["target_specific_request_sent"] for row in (first, second, third))
    assert len({row["operation_id"] for row in (first, second, third)}) == 3
    assert first["run_uuid"] == second["run_uuid"] == third["run_uuid"] == run_a
    assert first["operation_id"] != other_run_same_condition["operation_id"]
    assert first["claim_verdict"].claim.id == other_run_same_condition["claim_verdict"].claim.id == claim.id
    assert first["claim_verdict"].claim.assertion_key == other_run_same_condition["claim_verdict"].claim.assertion_key
    assert first["operation_schema_version"] == 3
    assert all(key in first for key in TARGET_OPERATION_V3_FIELDS)
    assert first["operation_id"] == target_operation_sha256(first)
    assert first["original_image_identity_sha256"] == first["claim_verdict"].original_image_identity[
        "original_image_identity_sha256"]
    assert first["original_image_context_id"] == first["claim_verdict"].original_image_identity[
        "original_image_context_id"]
    prompts_and_sizes = model.calls[-3:]
    assert len({prompt for prompt, _ in prompts_and_sizes}) == 1
    first_prompt = prompts_and_sizes[0][0]
    assert "Claim: there is a red car" in first_prompt
    assert all(size == scene.size for _, size in prompts_and_sizes)
    assert "denoised" not in first_prompt and "trajectory_state" not in first_prompt
    assert "priority score" not in first_prompt and "condition_id" not in first_prompt
    assert first["claim_verdict"].status == SUPPORTED
    assert first["claim_verdict"].verified is False
    assert first["independent"] is False
    assert first["evidence_view"] == "original" and first["model_id"] == "qwen-test"
    assert first["resolution_status"] == "unresolved_same_family_machine_output"
    target_rows = [row for row in toolbox.usage.calls if row.purpose == "targeted_claim_inspection"]
    assert len(target_rows) == 4


@pytest.mark.parametrize("machine_verdict,expected_status", [
    ("supported", SUPPORTED), ("contradicted", UNSUPPORTED), ("uncertain", UNCERTAIN),
    ("not_assessable", UNCERTAIN),
])
def test_target_inspection_verdicts_are_structured_and_not_human_truth(scene, machine_verdict, expected_status):
    model = ScriptedVLM("qwen-test", "qwen", rules=[
        (r"You are assessing one visual claim", _target_reply(machine_verdict))])
    result = ClaimVerifier(Toolbox(generator=model, verifier=model)).inspect_target(
        Claim("c1", "a claim", K_OBJECT, "car", "car"), ctx_for(scene), condition_id="E")
    assert result["status"] == "completed" and result["inspection_completed"] is True
    assert result["machine_verdict"] == machine_verdict
    assert result["claim_verdict"].status == expected_status
    assert result["claim_verdict"].verified is False
    assert result["claim_verdict"].evidence[0].independent is False
    assert result["resolution_status"] == "unresolved_same_family_machine_output"


def test_target_verification_prompt_and_result_provenance_are_separate_from_human_labels(scene):
    from src.claim_verifier import TARGET_INSPECTION_PROMPT
    model = ScriptedVLM("qwen-test", "qwen", rules=[
        (r"You are assessing one visual claim", _target_reply("supported", "red paint is visible"))])
    model.revision = "immutable-revision"
    model.checkpoint_identity = {"model_id": "org/qwen", "revision": "immutable-revision"}
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker())
    toolbox.verification_strategy = "self"
    toolbox.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
    claim = Claim("claim-1", "the car is red", K_ATTRIBUTE, "car", "red")
    result = ClaimVerifier(toolbox).inspect_target(claim, ctx_for(scene), condition_id="E",
        run_uuid="11111111-1111-4111-8111-111111111111")
    assert result["policy_version"] == "original-claim-inspection-v1"
    assert result["verification_prompt_version"] == "original-atomic-claim-verification-v2.0.0"
    prompt, image_size = model.calls[-1]
    assert prompt == TARGET_INSPECTION_PROMPT.format(selected_claim=claim.text)
    assert image_size == scene.size
    assert all(marker not in prompt.casefold() for marker in (
        "condition e", "arm e", "selector", "ranking", "score", "priority", "transformation", "denoised"))
    record = result["verification_result"]
    assert record["strategy"] == "self"
    assert record["verifier_model_id"] == model.model_id
    assert record["verifier_revision"] == "immutable-revision"
    assert record["verdict"] == "supported"
    assert record["visible_evidence"] == "red paint is visible"
    assert record["confidence"] is None
    assert record["prompt_version"] == "original-atomic-claim-verification-v2.0.0"
    assert record["prompt_sha256"] == result["prompt_sha256"]
    assert record["execution_status"] == "completed" and record["error"] is None
    assert record["human_annotation"] is None
    assert result["claim_verdict"].verified is False


@pytest.mark.parametrize("reply", ["not json", "{}", '{"verdict":"maybe","visible_evidence":"x","limitations":"y"}',
                                    '{"verdict":"supported","visible_evidence":3,"limitations":"y"}',
                                    '{"verdict":"supported","limitations":"y"}',
                                    '{"verdict":"supported","visible_evidence":"","limitations":"y"}',
                                    '{"verdict":"supported","visible_evidence":"   ","limitations":"y"}',
                                    '{"verdict":"supported","visible_evidence":"a claim","limitations":"y"}',
                                    '{"verdict":"contradicted_unsupported","visible_evidence":"a claim","limitations":"y"}'])
def test_target_inspection_invalid_response_is_not_completed(scene, reply):
    model = ScriptedVLM("qwen-test", "qwen", rules=[(r"You are assessing one visual claim", reply)])
    tracker = UsageTracker()
    result = ClaimVerifier(Toolbox(generator=model, verifier=model, usage=tracker)).inspect_target(
        Claim("c1", "a claim", K_OBJECT, "car", "car"), ctx_for(scene), condition_id="E")
    assert result["status"] == "invalid_response"
    assert result["successful_target_specific_calls"] == 1
    assert result["inspection_completed"] is False
    assert tracker.n_calls == 1  # API response succeeded, schema validation did not.


def test_target_inspection_provider_failure_and_budget_refusal_are_not_usage_rows(scene):
    from src.vision_types import BudgetExceeded, VLMUnavailable

    class FailingVLM(ScriptedVLM):
        def _generate(self, *args, **kwargs):
            raise VLMUnavailable("scripted timeout")

    claim = Claim("c1", "a claim", K_OBJECT, "car", "car")
    model = FailingVLM("qwen-test", "qwen")
    tracker = UsageTracker()
    failed = ClaimVerifier(Toolbox(generator=model, verifier=model, usage=tracker)).inspect_target(
        claim, ctx_for(scene), condition_id="E")
    assert failed["status"] == "provider_failed" and failed["target_specific_request_invoked"]
    assert failed["successful_target_specific_calls"] == 0 and tracker.n_calls == 0
    capped = UsageTracker(max_calls=0)
    refused = ClaimVerifier(Toolbox(generator=model, verifier=model, usage=capped)).inspect_target(
        claim, ctx_for(scene), condition_id="E")
    assert refused["status"] == "budget_exhausted"
    assert refused["target_specific_request_invoked"] is False and capped.n_calls == 0
    remote = ScriptedVLM("remote-test", "qwen")
    remote.remote = True
    remote_tracker = UsageTracker()
    remote_refusal = ClaimVerifier(Toolbox(generator=remote, verifier=remote, usage=remote_tracker)).inspect_target(
        claim, ctx_for(scene), condition_id="E")
    assert remote_refusal["status"] == "remote_provider_refused"
    assert remote_refusal["target_specific_request_sent"] is False and remote_tracker.n_calls == 0


def test_parser_v6_masks_only_hedged_clauses_and_keeps_visible_neighbors():
    captions = [
        ("A red sports car is parked indoors, likely in a museum, with red ropes surrounding it.",
         {"sports car", "indoors", "there are ropes", "the rope is red"}, {"museum"}),
        ("The car's design suggests it is vintage, with a sleek body and distinctive headlights.",
         {"the body is sleek", "the headlight is distinctive"}, {"vintage"}),
        ("A car is displayed beside informational panels and other vehicles.",
         {"a car", "there are panels", "the panel is informational", "there are vehicles",
          "the car is beside the panel", "the car is beside the vehicle"}, set()),
        ("A red car, with white stripes, is displayed beside panels, and a bus is behind it, likely in a museum, with red ropes surrounding it.",
         {"there is a car", "there are stripes", "panels", "bus", "there are ropes"}, {"museum"}),
    ]
    for caption, required, forbidden in captions:
        extractor = ClaimExtractor()
        claims = extractor.extract(caption)
        claim_text = " | ".join(c.text.casefold() for c in claims)
        for item in required:
            assert item in claim_text, (caption, item, claim_text)
        for item in forbidden:
            assert item not in claim_text, (caption, item, claim_text)
        if "likely" in caption or "suggests" in caption:
            expected_fragment = "likely in a museum" if "likely in a museum" in caption else "suggests it is vintage"
            diagnostic = next(row for row in extractor.last_debug["rejected_fragments"]
                              if row["source_text"].casefold() == expected_fragment.casefold())
            start, end = diagnostic["source_span"]
            assert caption[start:end] == diagnostic["source_text"]
            assert diagnostic["reason"] and diagnostic["parser_version"] == "shallow-grammar-v8-visual-candidate"


def test_parser_v6_preserves_facts_after_hedges_and_coordinated_predicates():
    captions = [
        ("The car is likely a vintage sports model and has round headlights.",
         {"there are headlights", "the headlight is round"}, {"vintage sports model"}),
        ("The car is likely a vintage model and sits beside a bus.",
         {"the car sits", "the car is beside the bus"}, {"vintage model"}),
        ("A person is probably a driver and is holding a red umbrella beside a bus.",
         {"there is an umbrella", "the umbrella is red", "the person is holding the umbrella", "the umbrella is beside the bus"}, {"driver"}),
    ]
    for caption, required, forbidden in captions:
        extractor = ClaimExtractor()
        claims = extractor.extract(caption)
        text = " | ".join(c.text.casefold() for c in claims)
        for expected in required:
            assert expected in text, (caption, expected, text)
        for excluded in forbidden:
            assert excluded not in text, (caption, excluded, text)


def test_assertion_identity_separates_atomic_properties_from_compound_categories():
    extractor = ClaimExtractor()
    red_claims = extractor.extract("There is a red vintage sports car.", "original")
    blue_claims = extractor.extract("There is a blue vintage sports car.", "gamma")
    red_object = next(c for c in red_claims if c.kind == K_OBJECT)
    blue_object = next(c for c in blue_claims if c.kind == K_OBJECT)
    red_attr = next(c for c in red_claims if c.kind == K_ATTRIBUTE and c.value == "red")
    blue_attr = next(c for c in blue_claims if c.kind == K_ATTRIBUTE and c.value == "blue")
    vintage_attr = next(c for c in red_claims if c.kind == K_ATTRIBUTE and c.value == "vintage")
    classic_attr = next(c for c in ClaimExtractor().extract("A classic sports car.")
                        if c.kind == K_ATTRIBUTE and c.value == "classic")
    vintage_only = next(c for c in ClaimExtractor().extract("A vintage sports car.")
                        if c.kind == K_ATTRIBUTE and c.value == "vintage")
    duplicate_caption = "There is a red red vintage car."
    duplicates = [c for c in extractor.extract(duplicate_caption, "brightness") if c.kind == K_OBJECT]
    assert red_object.qualifiers == blue_object.qualifiers == ()
    assert red_object.text == blue_object.text == "there is a car"
    red_category = next(c for c in red_claims if c.property_name == "category")
    blue_category = next(c for c in blue_claims if c.property_name == "category")
    assert red_category.value == blue_category.value == "sports car"
    assert red_category.assertion_key == blue_category.assertion_key
    assert red_object.assertion_key == blue_object.assertion_key  # object existence/category only
    assert red_attr.assertion_key != blue_attr.assertion_key
    assert vintage_attr.text == "the car is vintage"
    assert classic_attr.assertion_key != vintage_only.assertion_key
    assert len(duplicates) == 1
    assert duplicates[0].qualifiers == ()


def test_atomic_car_properties_and_compound_category_need_their_own_evidence(scene):
    from src.text_matching import TextMatcher
    extractor = ClaimExtractor()
    red_claims = extractor.extract("A red vintage sports car.")
    blue_claims = extractor.extract("A blue vintage sports car.")
    red = next(c for c in red_claims if c.kind == K_ATTRIBUTE and c.value == "red")
    blue = next(c for c in blue_claims if c.kind == K_ATTRIBUTE and c.value == "blue")
    vintage = next(c for c in red_claims if c.kind == K_ATTRIBUTE and c.value == "vintage")
    base_car = next(c for c in red_claims if c.kind == K_OBJECT)
    sports = next(c for c in red_claims if c.kind == K_ATTRIBUTE and c.property_name == "category")
    verifier = ClaimVerifier(tb(), VerifierConfig())
    det = Detection(label="car", box=CAR, score=0.95, source="fixture")
    red_context = ctx_for(scene, [det])
    blue_context = ctx_for(scene, [det])
    red_context._claim_region_associations = verifier.resolve_subject_dependencies([base_car, red], red_context)
    blue_base = next(c for c in blue_claims if c.kind == K_OBJECT)
    blue_context._claim_region_associations = verifier.resolve_subject_dependencies([blue_base, blue], blue_context)
    red_evidence = verifier._ev_attribute(red_context, red)
    blue_evidence = verifier._ev_attribute(blue_context, blue)
    assert any(e.direction > 0 and e.kind == "pixel_stats" for e in red_evidence)
    assert any(e.direction < 0 and e.kind == "pixel_stats" for e in blue_evidence)
    assert vintage.kind == K_ATTRIBUTE and vintage.value == "vintage"
    generic_head_evidence = verifier._ev_object(ctx_for(scene, [det]), base_car)
    assert any(e.kind == "detector" and e.direction > 0 for e in generic_head_evidence)
    generic_category_evidence = verifier._ev_attribute(ctx_for(scene, [det]), sports)
    assert not any(e.kind == "detector" and e.direction > 0 for e in generic_category_evidence)
    car = next(c for c in ClaimExtractor().extract("A car.") if c.kind == K_OBJECT)
    car_evidence = verifier._ev_object(ctx_for(scene, [det]), car)
    assert any(e.kind == "detector" and e.direction > 0 for e in car_evidence)
    # The ranked assertion remains the complete atomic proposition, not a head noun.
    assert TextMatcher().agreement(red.text, "the car is red") > TextMatcher().agreement(red.text, "a car")


def test_full_verify_keeps_car_existence_color_and_optional_sports_category_separate(scene):
    claims = ClaimExtractor().extract("A red sports car.")
    for claim in claims:
        claim.entity_id = "vehicle-1"
    context = ctx_for(scene, [Detection(label="car", box=CAR, score=0.95,
                                        source="fixture", entity_id="vehicle-1")])
    verifier = ClaimVerifier(tb(), VerifierConfig(priors=Priors(pixel_colour=0.70)))
    results = {v.claim.id: v for v in verifier.verify(claims, context)}
    base = next(c for c in claims if c.kind == K_OBJECT)
    red = next(c for c in claims if c.kind == K_ATTRIBUTE and c.value == "red")
    sports = next(c for c in claims if c.kind == K_ATTRIBUTE and c.property_name == "category")
    assert results[base.id].status == SUPPORTED
    assert results[red.id].status == SUPPORTED
    assert results[sports.id].status == UNCERTAIN
    assert not any(e.kind == "detector" and e.direction > 0 for e in results[sports.id].evidence)
    assert results[red.id].subject_dependency["base_object_record_id"] == base.record_id
    assert results[sports.id].subject_dependency["base_object_record_id"] == base.record_id


def test_full_verify_same_entity_can_have_base_object_category_and_attribute_evidence(scene):
    claims = ClaimExtractor().extract("A red sports car.")
    for claim in claims:
        claim.entity_id = "vehicle-1"
    context = ctx_for(scene, [
        Detection(label="car", box=CAR, score=0.95, source="fixture", entity_id="vehicle-1"),
        Detection(label="sports car", box=CAR, score=0.99, source="fixture", entity_id="vehicle-1"),
    ])
    verifier = ClaimVerifier(tb(), VerifierConfig(priors=Priors(pixel_colour=0.70)))
    results = {v.claim.id: v for v in verifier.verify(claims, context)}
    base = next(c for c in claims if c.kind == K_OBJECT)
    red = next(c for c in claims if c.kind == K_ATTRIBUTE and c.value == "red")
    sports = next(c for c in claims if c.kind == K_ATTRIBUTE and c.property_name == "category")
    assert results[base.id].status == SUPPORTED
    assert results[red.id].status == SUPPORTED
    assert results[sports.id].status == SUPPORTED
    assert results[red.id].subject_dependency["base_object_record_id"] == base.record_id
    assert results[sports.id].subject_dependency["base_object_record_id"] == base.record_id


def test_full_verify_does_not_transfer_verdicts_between_same_head_entities(scene):
    claims = [
        Claim("car-1", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-1"),
        Claim("car-2", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-2"),
        Claim("red-1", "the car is red", K_ATTRIBUTE, subject="car", value="red", entity_id="car-1"),
        Claim("blue-2", "the car is blue", K_ATTRIBUTE, subject="car", value="blue", entity_id="car-2"),
    ]
    detections = [
        Detection(label="car", box=CAR, score=0.99, source="same-family", family="vlm:genfam", entity_id="car-1"),
        Detection(label="car", box=BOX, score=0.99, source="independent", entity_id="car-2"),
    ]
    context = ctx_for(scene, detections)
    verifier = ClaimVerifier(tb(), VerifierConfig(priors=Priors(pixel_colour=0.70)))
    results = {v.claim.id: v for v in verifier.verify(claims, context)}
    assert results["car-1"].status == UNCERTAIN  # same-family-only support
    assert results["car-2"].status == SUPPORTED
    assert results["red-1"].subject_dependency["base_object_record_id"] == claims[0].record_id
    assert results["blue-2"].subject_dependency["base_object_record_id"] == claims[1].record_id
    assert results["red-1"].status == UNCERTAIN
    assert results["blue-2"].status == SUPPORTED


def test_full_verify_keeps_missing_entity_association_explicit(scene):
    claims = [
        Claim("car-1", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-1"),
        Claim("car-2", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-2"),
        Claim("red", "the car is red", K_ATTRIBUTE, subject="car", value="red"),
    ]
    context = ctx_for(scene, [
        Detection(label="car", box=CAR, score=0.99, source="fixture", entity_id="car-1"),
        Detection(label="car", box=BOX, score=0.99, source="fixture", entity_id="car-2"),
    ])
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(claims, context)}
    dependency = results["red"].subject_dependency
    assert dependency["status"] == "ambiguous_head_match"
    assert dependency["candidate_base_object_record_ids"] == [claims[0].record_id, claims[1].record_id]
    assert results["red"].status == UNCERTAIN
    assert results["red"].evidence == []
    assert "dependent evidence was withheld" in results["red"].rationale
    assert results["red"].to_dict()["subject_dependency"] == dependency


def test_phase15_a1_unique_base_object_region_supports_red_but_not_optional_category(scene):
    claims = ClaimExtractor().extract("A red sports car.")
    detection = Detection(label="car", box=CAR, score=0.95, source="fixture")
    results = {v.claim.record_id: v for v in ClaimVerifier(
        tb(), VerifierConfig(priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, [detection]))}
    base = next(c for c in claims if c.kind == K_OBJECT)
    red = next(c for c in claims if c.kind == K_ATTRIBUTE and c.value == "red")
    sports = next(c for c in claims if c.kind == K_ATTRIBUTE and c.property_name == "category")
    red_result = results[red.record_id]
    assert results[base.record_id].status == SUPPORTED
    assert red_result.status == SUPPORTED
    assert results[sports.record_id].status == UNCERTAIN
    dependency = red_result.subject_dependency
    assert dependency["status"] == "linked"
    assert dependency["association_method"] == "unique_base_assertion_and_unique_subject_region"
    assert dependency["evidence_region_id"] == detection.region_id
    assert detection.detection_id in dependency["detection_ids"]
    assert any(e.kind == "pixel_stats" and e.region == CAR and e.direction > 0 for e in red_result.evidence)
    serialized = red_result.to_dict()
    assert serialized["subject_dependency"]["evidence_region_id"] == detection.region_id
    assert any(e["region"] == CAR.to_list() and e["direction"] == 1 for e in serialized["evidence"])


def test_phase15_a2_ambiguous_same_head_objects_cannot_use_one_regions_pixel_evidence(scene):
    claims = [
        Claim("car-1", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-1"),
        Claim("car-2", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-2"),
        Claim("red", "the car is red", K_ATTRIBUTE, subject="car", value="red"),
    ]
    detections = [Detection(label="car", box=CAR, score=0.99, source="fixture", entity_id="car-1"),
                  Detection(label="car", box=BOX, score=0.99, source="fixture", entity_id="car-2")]
    results = {v.claim.id: v for v in ClaimVerifier(tb(), VerifierConfig(
        priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, detections))}
    red = results["red"]
    assert red.status == UNCERTAIN
    assert red.subject_dependency["status"] == "ambiguous_head_match"
    assert red.subject_dependency["candidate_entity_ids"] == ["car-1", "car-2"]
    assert set(red.subject_dependency["candidate_region_ids"]) == {d.region_id for d in detections}
    assert red.evidence == []
    assert red.to_dict()["subject_dependency"] == red.subject_dependency


def test_phase15_a3_explicit_distinct_entities_keep_color_evidence_separate(scene):
    claims = [
        Claim("car-1", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-1"),
        Claim("car-2", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-2"),
        Claim("red-1", "the car is red", K_ATTRIBUTE, subject="car", value="red", entity_id="car-1"),
        Claim("blue-2", "the car is blue", K_ATTRIBUTE, subject="car", value="blue", entity_id="car-2"),
    ]
    detections = [Detection(label="car", box=CAR, score=0.99, source="fixture", entity_id="car-1"),
                  Detection(label="car", box=BOX, score=0.99, source="fixture", entity_id="car-2")]
    results = {v.claim.id: v for v in ClaimVerifier(tb(), VerifierConfig(
        priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, detections))}
    for claim_id, detection, color in (("red-1", detections[0], "red"), ("blue-2", detections[1], "blue")):
        verdict = results[claim_id]
        assert verdict.status == SUPPORTED
        assert verdict.subject_dependency["status"] == "linked"
        assert verdict.subject_dependency["base_object_entity_id"] == detection.entity_id
        assert verdict.subject_dependency["evidence_region_id"] == detection.region_id
        assert all(e.region == detection.box for e in verdict.evidence if e.region is not None)
        assert any(e.kind == "pixel_stats" and e.direction == 1 and color in e.detail for e in verdict.evidence)
        assert verdict.to_dict()["subject_dependency"] == verdict.subject_dependency


def test_phase15_a4_wrong_entity_id_refuses_region_evidence(scene):
    claims = [Claim("car", "there is a car", K_OBJECT, subject="car", value="car", entity_id="car-1"),
              Claim("red", "the car is red", K_ATTRIBUTE, subject="car", value="red", entity_id="not-car-1")]
    detections = [Detection(label="car", box=CAR, score=0.99, source="fixture", entity_id="car-1")]
    results = {v.claim.id: v for v in ClaimVerifier(tb(), VerifierConfig(
        priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, detections))}
    red = results["red"]
    assert red.status == UNCERTAIN
    assert red.subject_dependency["status"] == "unresolved_entity_id_mismatch"
    assert red.evidence == []
    assert red.to_dict()["subject_dependency"]["requested_entity_id"] == "not-car-1"


def test_phase15_a5_generic_car_and_red_property_do_not_depend_on_sports_category(scene):
    claims = ClaimExtractor().extract("A red sports car.")
    detection = Detection(label="car", box=CAR, score=0.95, source="fixture")
    results = {v.claim.record_id: v for v in ClaimVerifier(tb(), VerifierConfig(
        priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, [detection]))}
    red = next(c for c in claims if c.kind == K_ATTRIBUTE and c.value == "red")
    sports = next(c for c in claims if c.kind == K_ATTRIBUTE and c.property_name == "category")
    assert results[red.record_id].status == SUPPORTED
    assert results[sports.record_id].status == UNCERTAIN
    assert results[red.record_id].subject_dependency["status"] == "linked"
    assert results[sports.record_id].subject_dependency["status"] == "linked"
    assert not any(e.kind == "detector" and e.direction > 0 for e in results[sports.record_id].evidence)
    assert results[red.record_id].to_dict()["status"] == SUPPORTED


def test_phase15_a6_duplicate_box_detections_collapse_but_distinct_regions_do_not(scene):
    claims = [Claim("car", "there is a car", K_OBJECT, subject="car", value="car"),
              Claim("red", "the car is red", K_ATTRIBUTE, subject="car", value="red")]
    duplicates = [Detection(label="car", box=CAR, score=0.90, source="query-a"),
                  Detection(label=" CAR ", box=CAR, score=0.99, source="query-b")]
    verifier = ClaimVerifier(tb(), VerifierConfig(priors=Priors(pixel_colour=0.70)))
    dedup_results = {v.claim.id: v for v in verifier.verify(claims, ctx_for(scene, duplicates))}
    red = dedup_results["red"]
    assert red.status == SUPPORTED
    assert red.subject_dependency["status"] == "linked"
    assert len(red.subject_dependency["candidate_region_ids"]) == 1
    assert red.subject_dependency["detection_ids"] == [duplicates[0].detection_id]
    assert red.to_dict()["subject_dependency"] == red.subject_dependency

    different_region_results = {v.claim.id: v for v in ClaimVerifier(tb(), VerifierConfig(
        priors=Priors(pixel_colour=0.70))).verify(claims, ctx_for(scene, duplicates + [
            Detection(label="car", box=BOX, score=0.80, source="second-object")]))}
    different = different_region_results["red"]
    assert different.status == UNCERTAIN
    assert different.subject_dependency["status"] == "ambiguous_region"
    assert len(different.subject_dependency["candidate_region_ids"]) == 2
    assert different.evidence == []
    assert different.to_dict()["subject_dependency"] == different.subject_dependency


def test_count_dependency_is_image_aggregate_and_duplicate_boxes_do_not_inflate_count(scene):
    claims = [Claim("car", "there is a car", K_OBJECT, subject="car", value="car"),
              Claim("count", "there are two cars", K_COUNT, subject="car", value="2")]
    detections = [Detection(label="car", box=CAR, score=0.95, source="fixture"),
                  Detection(label="car", box=CAR, score=0.80, source="duplicate-query"),
                  Detection(label="car", box=BOX, score=0.90, source="fixture")]
    verifier = ClaimVerifier(tb(), VerifierConfig(priors=Priors(count=0.70)))
    results = {v.claim.id: v for v in verifier.verify(claims, ctx_for(scene, detections))}
    count = results["count"]
    assert count.status == SUPPORTED
    assert count.subject_dependency["status"] == "linked_aggregate"
    assert count.subject_dependency["association_method"] == "unique_base_assertion_aggregate_count"
    assert len(count.subject_dependency["candidate_region_ids"]) == 2
    assert any(e.kind == "detector" and e.direction == 1 and "counted 2" in e.detail for e in count.evidence)
    assert count.subject_dependency["endpoint_identity_schema_version"] == 1
    assert count.subject_dependency["base_object_assertions"][0]["record_id"] == claims[0].record_id
    assert count.subject_dependency["linked_detection_records"] == []
    assert count.to_dict()["subject_dependency"] == count.subject_dependency


def _rel_claims(*, people=("person-1",), cars=("car-1",), subject_id=None, object_id=None, action=False):
    claims = [Claim(f"base-{entity}", f"there is a {noun}", K_OBJECT, noun, noun, entity_id=entity)
              for noun, entities in (("person", people), ("car", cars)) for entity in entities]
    if action:
        target = Claim("target", "the person is holding a car", K_ACTION, "person", "hold", "car",
                       entity_id=subject_id or "", object_entity_id=object_id or "")
    else:
        target = Claim("target", "the person is left of the car", K_RELATION, "person", "left of", "car",
                       entity_id=subject_id or "", object_entity_id=object_id or "")
    return claims + [target]


def _rel_detections(people=("person-1",), cars=("car-1",)):
    return ([Detection("person", CAR, 0.99, "fixture", entity_id=entity) for entity in people]
            + [Detection("car", BOX, 0.99, "fixture", entity_id=entity) for entity in cars])


def test_phase16_b1_relation_with_unique_subject_and_object_is_evaluated(scene):
    claims = _rel_claims(subject_id="person-1", object_id="car-1")
    detections = _rel_detections()
    results = {v.claim.id: v for v in ClaimVerifier(tb(), VerifierConfig(priors=Priors(geometry=0.70))).verify(
        claims, ctx_for(scene, detections))}
    relation = results["target"]
    assert relation.status == SUPPORTED
    assert relation.subject_dependency["status"] == relation.object_dependency["status"] == "linked"
    assert relation.subject_dependency["evidence_region_id"] == detections[0].region_id
    assert relation.object_dependency["evidence_region_id"] == detections[1].region_id
    assert any(e.kind == "geometry" and e.region == BOX.union(CAR) for e in relation.evidence)
    assert relation.to_dict()["subject_dependency"] == relation.subject_dependency
    assert relation.to_dict()["object_dependency"] == relation.object_dependency
    for dependency, endpoint_claim, detection in (
            (relation.subject_dependency, claims[0], detections[0]),
            (relation.object_dependency, claims[1], detections[1])):
        assert dependency["endpoint_identity_schema_version"] == 1
        assert dependency["endpoint_text"] == endpoint_claim.subject
        assert dependency["base_object_assertions"][0]["record_id"] == endpoint_claim.record_id
        assert dependency["linked_detection_records"][0]["detection_id"] == detection.detection_id
        assert dependency["linked_detection_records"][0]["region_id"] == detection.region_id
        assert dependency["linked_detection_records"][0]["evidence_view"] == "original"
        assert dependency["linked_detection_records"][0]["original_image"] is True


def test_phase16_b2_unique_subject_ambiguous_object_stays_unresolved(scene):
    claims = _rel_claims(cars=("car-1", "car-2"), subject_id="person-1")
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(
        claims, ctx_for(scene, _rel_detections(cars=("car-1", "car-2"))))}
    relation = results["target"]
    assert relation.status == UNCERTAIN and relation.verified is False
    assert relation.subject_dependency["status"] == "linked"
    assert relation.object_dependency["status"] == "ambiguous_head_match"
    assert relation.evidence == [] and relation.support == 0
    serialized = relation.to_dict()
    assert serialized["object_dependency"] == relation.object_dependency
    assert serialized["evidence"] == []


def test_phase16_b3_ambiguous_subject_unique_object_stays_unresolved(scene):
    claims = _rel_claims(people=("person-1", "person-2"), object_id="car-1")
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(
        claims, ctx_for(scene, _rel_detections(people=("person-1", "person-2"))))}
    relation = results["target"]
    assert relation.status == UNCERTAIN
    assert relation.subject_dependency["status"] == "ambiguous_head_match"
    assert relation.object_dependency["status"] == "linked"
    assert relation.evidence == []
    assert relation.to_dict()["subject_dependency"] == relation.subject_dependency


def test_phase16_b4_both_relation_endpoints_ambiguous(scene):
    claims = _rel_claims(people=("person-1", "person-2"), cars=("car-1", "car-2"))
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(
        claims, ctx_for(scene, _rel_detections(people=("person-1", "person-2"), cars=("car-1", "car-2"))))}
    relation = results["target"]
    assert relation.status == UNCERTAIN and relation.evidence == []
    assert relation.subject_dependency["status"] == relation.object_dependency["status"] == "ambiguous_head_match"
    assert relation.to_dict()["object_dependency"] == relation.object_dependency


def test_phase16_b5_mismatched_object_entity_identity_is_rejected(scene):
    claims = _rel_claims(subject_id="person-1", object_id="not-car-1")
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(claims, ctx_for(scene, _rel_detections()))}
    relation = results["target"]
    assert relation.status == UNCERTAIN
    assert relation.object_dependency["status"] == "unresolved_entity_id_mismatch"
    assert relation.evidence == []
    assert relation.to_dict()["object_dependency"]["requested_entity_id"] == "not-car-1"


def test_phase16_b6_explicit_same_head_object_id_uses_its_own_region(scene):
    claims = _rel_claims(cars=("car-1", "car-2"), subject_id="person-1", object_id="car-2")
    people_and_cars = _rel_detections(cars=("car-1", "car-2"))
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(claims, ctx_for(scene, people_and_cars))}
    relation = results["target"]
    chosen_car = next(d for d in people_and_cars if d.entity_id == "car-2")
    assert relation.object_dependency["status"] == "linked"
    assert relation.object_dependency["base_object_entity_id"] == "car-2"
    assert relation.object_dependency["evidence_region_id"] == chosen_car.region_id
    geometry = next(e for e in relation.evidence if e.kind == "geometry")
    assert geometry.region == CAR.union(chosen_car.box)
    assert relation.to_dict()["object_dependency"] == relation.object_dependency


def test_phase16_b7_intransitive_action_needs_no_synthetic_object_endpoint(scene):
    from src.stubs import ScriptedVLM
    claims = [Claim("person", "there is a person", K_OBJECT, "person", "person", entity_id="person-1"),
              Claim("running", "the person is running", K_ACTION, "person", "run", entity_id="person-1")]
    detections = [Detection("person", BOX, 0.99, "fixture", entity_id="person-1")]
    verifier = ClaimVerifier(tb(ScriptedVLM(rules=[(r"Describe the scene", "running")])))
    results = {v.claim.id: v for v in verifier.verify(claims, ctx_for(scene, detections))}
    action = results["running"]
    assert action.status == UNCERTAIN  # scripted evidence is explicitly simulated
    assert action.subject_dependency["status"] == "linked"
    assert action.object_dependency is None
    assert action.to_dict()["object_dependency"] is None


def test_phase16_b8_transitive_action_with_ambiguous_object_is_not_supported(scene):
    claims = [Claim("person", "there is a person", K_OBJECT, "person", "person", entity_id="person-1"),
              Claim("cup-1", "there is a cup", K_OBJECT, "cup", "cup", entity_id="cup-1"),
              Claim("cup-2", "there is a cup", K_OBJECT, "cup", "cup", entity_id="cup-2"),
              Claim("holding", "the person is holding a cup", K_ACTION, "person", "hold", "cup",
                    entity_id="person-1")]
    detections = [Detection("person", BOX, 0.99, "fixture", entity_id="person-1"),
                  Detection("cup", CAR, 0.9, "fixture", entity_id="cup-1"),
                  Detection("cup", BBox(220, 50, 260, 90), 0.9, "fixture", entity_id="cup-2")]
    results = {v.claim.id: v for v in ClaimVerifier(tb()).verify(claims, ctx_for(scene, detections))}
    action = results["holding"]
    assert action.status == UNCERTAIN and action.evidence == []
    assert action.subject_dependency["status"] == "linked"
    assert action.object_dependency["status"] == "ambiguous_head_match"
    assert action.to_dict()["object_dependency"] == action.object_dependency


def test_phase16_claim_schema_v2_adds_explicit_object_identity_without_changing_v1_keys():
    legacy = Claim("r", "person left of car", K_RELATION, "person", "left of", "car")
    legacy_dict = legacy.to_dict()
    old_key = legacy.assertion_key
    legacy_dict.pop("claim_schema_version")
    legacy_dict.pop("object_entity_id", None)
    restored_legacy = Claim.from_dict(legacy_dict)
    assert restored_legacy.assertion_key == old_key
    assert restored_legacy.object_entity_id == ""

    explicit = Claim("r", "person left of car 2", K_RELATION, "person", "left of", "car",
                     object_entity_id="car-2")
    restored_v2 = Claim.from_dict(explicit.to_dict())
    assert restored_v2.object_entity_id == "car-2"
    assert restored_v2.assertion_key == explicit.assertion_key
    with pytest.raises(ValueError, match="cannot carry object_entity_id"):
        Claim.from_dict({**explicit.to_dict(), "claim_schema_version": 1})


@pytest.mark.parametrize("caption,accepted,rejected", [
    ("The car is likely a vintage sports model but has round headlights.", {"the headlight is round"}, {"vintage sports model"}),
    ("The car is probably old but is red and has round headlights.", {"the car is red", "the headlight is round"}, {"old"}),
    ("The car is likely classic, yet its red body and round headlights are visible.", {"body is red", "headlight is round"}, {"classic"}),
            ("The car's design suggests it is vintage but has a sleek body and distinctive headlights.", {"the body is sleek", "the headlight is distinctive"}, {"vintage"}),
    ("A red car is parked, probably in a museum, but has round headlights and a blue stripe.", {"the car is red", "the car is parked", "the headlight is round", "the stripe is blue"}, {"museum"}),
])
def test_parser_v6_hedge_scope_preserves_post_but_yet_properties(caption, accepted, rejected):
    extractor = ClaimExtractor()
    claims = extractor.extract(caption)
    text = " | ".join(c.text.casefold() for c in claims)
    for proposition in accepted:
        assert proposition in text, (caption, proposition, text)
    for proposition in rejected:
        assert proposition not in text, (caption, proposition, text)
    for row in extractor.last_debug["rejected_fragments"]:
        if row["candidate_type"] == "hedged_clause":
            start, end = row["source_span"]
            assert caption[start:end] == row["source_text"]
            assert row["parser_version"] == "shallow-grammar-v8-visual-candidate"


def test_each_malformed_fragment_fixture_has_its_own_auditable_rejection():
    cases = [
        ("There is a parked indoors likely.", "parked indoors", "locative phrase"),
        ("The likely is parked.", "likely is parked", "hedged/speculative clause"),
        ("There is an indicated.", "there is an indicated", "no recoverable noun head"),
        ("There is an informational.", "informational", "no recoverable noun head"),
        ("There is a car's design suggested to be vintage.", "suggested to be vintage", "hedged/speculative clause"),
    ]
    for caption, expected_source, expected_reason in cases:
        extractor = ClaimExtractor()
        claims = extractor.extract(caption)
        row = next((item for item in extractor.last_debug["rejected_fragments"]
                    if item["source_text"].casefold() == expected_source.casefold()), None)
        assert row is not None, caption
        assert expected_reason in row["reason"].casefold(), row
        assert row["source_span"] is not None and caption[slice(*row["source_span"])].casefold() == expected_source.casefold()
        assert not any(expected_source.casefold() in claim.text.casefold() for claim in claims), (caption, claims)


def test_phase26_batched_self_inspection_binds_original_image_and_blinds_selector_metadata(scene):
    model = _LocalBatchVerifier()
    usage = UsageTracker()
    toolbox = Toolbox(generator=model, verifier=model, usage=usage,
                      verification_strategy="self", verification_prompt_version="phase26-test-v2")
    verifier = ClaimVerifier(toolbox)
    ctx = ctx_for(scene)
    claims = [Claim("c1", "a red car", K_OBJECT, "car", "car", candidate="gamma",
                    transformation_id="gamma", transformation_provenance={"private_selector_score": 0.99}),
              Claim("c2", "a blue box", K_OBJECT, "box", "box", candidate="denoised",
                    transformation_id="denoised", transformation_provenance={"private_selector_score": 0.02})]
    run_uuid = "7d64b951-0ac4-4baa-9d6e-01a9e9863dd6"
    rows = verifier.inspect_targets_batch(claims, ctx, condition_id="E", run_uuid=run_uuid)
    assert len(rows) == 2 and all(row["status"] == "completed" for row in rows)
    assert len(model.calls) == 1 and usage.n_calls == 1  # N claim assessments share one actual model call
    call = model.calls[0]
    assert len(call["images"]) == 1
    assert call["images"][0].convert("RGB").tobytes() == scene.convert("RGB").tobytes()
    assert call["json_mode"] and call["temperature"] == 0.0
    # The prompt receives only the claims and opaque IDs, not candidate, arm, score, or selection rationale.
    assert '"request_id":"claim_01","claim":"a red car"' in call["prompt"]
    assert '"request_id":"claim_02","claim":"a blue box"' in call["prompt"]
    assert "private_selector_score" not in call["prompt"]
    assert "gamma" not in call["prompt"] and "denoised" not in call["prompt"]
    assert '"condition_id"' not in call["prompt"] and "condition_id=E" not in call["prompt"]
    assert "Do not copy or paraphrase the claim as evidence" in call["prompt"]
    assert "If you cannot give an image observation distinct from the claim, use uncertain" in call["prompt"]
    for row in rows:
        operation = row["operation"]
        verdict = row["claim_verdict"]
        assert operation["run_uuid"] == run_uuid
        assert operation["image_sha256"] == ctx.original_image_identity.pixel_sha256
        assert operation["original_image_identity_sha256"] == ctx.original_image_identity.sha256
        assert operation["image_width"] == scene.width and operation["image_height"] == scene.height
        assert operation["evidence_view"] == "original" and operation["independent"] is False
        assert operation["model_id"] == model.model_id
        assert operation["operation_id"] == target_operation_sha256(operation)
        assert verdict.verified is False and verdict.evidence[0].independent is False
        assert verdict.evidence[0].original_image_identity["original_image_identity_sha256"] == ctx.original_image_identity.sha256


def test_phase26_1_batched_prompt_version_is_explicit_when_no_override(scene):
    model = _LocalBatchVerifier()
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker(), verification_strategy="self")
    claim = Claim("c1", "a red car", K_OBJECT, "car", "car")
    row = ClaimVerifier(toolbox).inspect_targets_batch(
        [claim], ctx_for(scene), condition_id="E",
        run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")[0]
    assert row["operation"]["verification_prompt_version"] == TARGET_INSPECTION_BATCH_PROMPT_VERSION


def test_phase26_target_operation_ids_separate_conditions_and_runs(scene):
    model = _LocalBatchVerifier()
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker(), verification_strategy="self")
    verifier = ClaimVerifier(toolbox)
    ctx = ctx_for(scene)
    claim = Claim("stable", "a red car", K_OBJECT, "car", "car")
    e = verifier.inspect_targets_batch([claim], ctx, condition_id="E",
                                       run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")[0]["operation"]
    f = verifier.inspect_targets_batch([claim], ctx, condition_id="F",
                                       run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")[0]["operation"]
    next_run = verifier.inspect_targets_batch([claim], ctx, condition_id="E",
                                              run_uuid="e56c6d80-3af3-4aaf-93d7-2a515b0572b9")[0]["operation"]
    assert e["claim_id"] == f["claim_id"] == next_run["claim_id"] == claim.id
    assert e["operation_id"] != f["operation_id"]
    assert e["operation_id"] != next_run["operation_id"]
    assert e["batch_call_id"] != f["batch_call_id"]
    assert all(operation["operation_id"] == target_operation_sha256(operation)
               for operation in (e, f, next_run))


def test_phase26_missing_or_blank_batch_evidence_stays_unresolved(scene):
    claim1 = Claim("one", "a red car", K_OBJECT, "car", "car")
    claim2 = Claim("two", "a blue box", K_OBJECT, "box", "box")
    model = _LocalBatchVerifier(omit_last=True)
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker(), verification_strategy="self")
    rows = ClaimVerifier(toolbox).inspect_targets_batch(
        [claim1, claim2], ctx_for(scene), condition_id="E",
        run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")
    assert rows[0]["status"] == "completed"
    assert rows[1]["status"] == "missing_assessment"
    assert rows[1]["operation"]["machine_verdict"] is None
    assert rows[1]["claim_verdict"] is None

    blank_model = _LocalBatchVerifier(blank_evidence=True)
    blank_toolbox = Toolbox(generator=blank_model, verifier=blank_model, usage=UsageTracker(),
                            verification_strategy="self")
    blank = ClaimVerifier(blank_toolbox).inspect_targets_batch(
        [claim1], ctx_for(scene), condition_id="G",
        run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")[0]
    assert blank["status"] == "invalid_response"
    assert blank["operation"]["machine_verdict"] is None

    echo_model = _LocalBatchVerifier()
    echo_model.echo_evidence = True
    echo = ClaimVerifier(Toolbox(generator=echo_model, verifier=echo_model, usage=UsageTracker(),
                                 verification_strategy="self")).inspect_targets_batch(
        [claim1], ctx_for(scene), condition_id="E",
        run_uuid="7d64b951-0ac4-4baa-9d6e-01a9e9863dd6")[0]
    assert echo["status"] == "invalid_response"
    assert "repeats" in echo["error"]
    assert echo["operation"]["machine_verdict"] is None


def test_visual_evidence_must_add_observation_beyond_claim_text():
    from src.text_matching import visual_evidence_is_nontrivial
    assert not visual_evidence_is_nontrivial("The square is blue.", "The square is blue.")
    assert not visual_evidence_is_nontrivial("There is a circle.", "A circle is visible.")
    assert visual_evidence_is_nontrivial("The square is blue.", "A blue square sits on a white background.")
    assert visual_evidence_is_nontrivial("There is a purple star.", "No star appears in the white area.")
