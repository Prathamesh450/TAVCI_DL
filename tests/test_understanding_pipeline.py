"""End-to-end pipeline tests with SCRIPTED components (plumbing/logic only; no scientific claims)."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.model_router import MODES
from src.output_formats import SIM_BANNER
from src.stubs import ScriptedGrounder, ScriptedOCR, ScriptedVLM
from src.toolbox import Toolbox
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline, candidate_score
from src.usage import UsageTracker
from src.vision_types import BBox, Detection, OriginalImageEvidenceContext, SUPPORTED, UNSUPPORTED, VLMUnavailable

CAR = BBox(40, 120, 181, 221)
BOX = BBox(250, 140, 331, 231)


@pytest.fixture
def img():
    im = Image.new("RGB", (400, 300), (90, 140, 90))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 120, 180, 220], fill=(200, 30, 30))
    d.rectangle([250, 140, 330, 230], fill=(60, 60, 200))
    d.point((0, 0), fill=(1, 2, 3))                      # marker so scripted rules can recognise the original
    return im


def dets():
    return [Detection("car", CAR, 0.7, "owlv2", True, "detector:owlv2"), Detection("box", BOX, 0.6, "owlv2", True, "detector:owlv2")]


def gen(caption="A red car on the grass."):
    return ScriptedVLM("gen-model", "genfam", default=caption)


def ver(target_verdict="uncertain"):
    import json
    target_answer = json.dumps({"verdict": target_verdict, "visible_evidence": "scripted visible details",
                                "limitations": "test double; not ground truth"})
    return ScriptedVLM("qwen-verifier", "qwen", rules=[
                                                       (r"You are assessing one visual claim", target_answer),
                                                       (r"What can be seen", "car, grass, box"), (r"main object in this image\?", "a red car"),
                                                       (r"colour", "red"), (r"Where does this photo", "outdoors on grass"),
                                                       (r"Describe the appearance", "red")])


def toolbox(generator=None, verifier=True, grounder=True, max_calls=None):
    return Toolbox(generator=generator or gen(), verifier=ver() if verifier else None,
                   grounder=ScriptedGrounder(dets()) if grounder else None, usage=UsageTracker(max_calls=max_calls))


def run(img, tb, **kw):
    return UnderstandingPipeline(tb, UnderstandingConfig(**kw)).run(img)


def test_balanced_run_produces_all_formats_flagged_simulated(img):
    r = run(img, toolbox(), mode="balanced")
    assert set(r.outputs) == {"short", "detailed", "comprehensive", "technical", "accessibility"}
    assert r.simulated and all(SIM_BANNER in t for t in r.outputs.values())
    assert "car" in r.outputs["detailed"].lower() and r.selected == "original"
    car = next(v for v in r.candidates["original"].verdicts if v.claim.value == "car")
    assert car.status == SUPPORTED and CAR in car.regions()
    assert r.ledger["simulated"] and r.usage["any_simulated"]


def test_mode_budget_is_enforced(img):
    tb = toolbox()
    r = run(img, tb, mode="fast")
    assert r.usage["model_calls"] <= MODES["fast"].max_calls
    assert tb.usage.max_calls is None                    # the user's own limit is restored afterwards


def test_user_budget_wins_over_mode_budget(img):
    tb = toolbox(max_calls=2)
    r = run(img, tb, mode="deep")
    assert r.usage["model_calls"] <= 2 and tb.usage.max_calls == 2


@pytest.mark.parametrize("effort", ["fast", "balanced", "deep"])
def test_tavci_keeps_selected_effort_and_legacy_enhancement_independent(img, effort):
    r = run(img, toolbox(max_calls=80), mode=effort, enable_enhancement=False, enable_tavci=True,
             tavci_transformations=("gamma",), tavci_targeted_claim_limit=0, tavci_extra_call_budget=3)
    assert r.mode == effort
    assert r.experiment_config["inference_mode"] == effort
    assert "gamma" in r.tavci["transformations"]


def test_without_verifier_nothing_vlm_based_is_called_supported(img):
    r = run(img, toolbox(verifier=False, grounder=False), mode="balanced")
    vs = r.candidates["original"].verdicts
    assert vs and all(v.status != SUPPORTED and not v.verified for v in vs)
    assert r.ledger["unverified_fraction"] == 1.0 and r.decision.action == "abstain"


def test_empty_original_global_caption_stops_instead_of_returning_heuristic_only(img):
    with pytest.raises(VLMUnavailable, match="stopped instead of returning a heuristic-only result"):
        run(img, toolbox(generator=gen(""), verifier=False, grounder=False), mode="fast")


def test_hallucinating_enhanced_candidate_does_not_win(img):
    marker = Image.new("RGB", (400, 300), (5, 5, 5))
    g = ScriptedVLM("gen-model", "genfam", rules=[(r".", lambda ims, p: "A red car on the grass with a pink elephant."
                                                   if ims and ims[0].getpixel((0, 0)) == (5, 5, 5) else "A red car on the grass.")])
    r = run(img, Toolbox(generator=g, verifier=ver(), grounder=ScriptedGrounder(dets())), mode="balanced", extra_candidates={"fake_enh": marker})
    assert r.selected == "original" and "No reliable enhancement improvement established" in r.selection_reason
    assert any("elephant" in c for c in r.candidates["fake_enh"].enhancement_dependent)
    assert "elephant" not in " ".join(r.outputs.values()).lower()


def test_candidate_that_adds_a_verified_true_object_can_win(img):
    marker = Image.new("RGB", (400, 300), (5, 5, 5))
    g = ScriptedVLM("gen-model", "genfam", rules=[(r".", lambda ims, p: "A red car and a box on the grass."
                                                   if ims and ims[0].getpixel((0, 0)) == (5, 5, 5) else "A red car.")])
    v = ScriptedVLM("qwen-verifier", "qwen", rules=[(r"What can be seen", "car, box, grass"), (r"main object in this image\?", "a box"),
                                                    (r"colour", "red"), (r"Describe the appearance", "red")])
    # detector "car" crop is answered "a box" by this verifier -> make the answer depend on the crop colour instead
    v.rules = [(p, r) for p, r in v.rules if "main object" not in p.pattern]
    import re
    v.rules.append((re.compile(r"main object in this image\?", re.I),
                    lambda ims, p: "a red car" if ims[0].getpixel((ims[0].width // 2, ims[0].height // 2))[0] > 150 else "a blue box"))
    r = run(img, Toolbox(generator=g, verifier=v, grounder=ScriptedGrounder(dets())), mode="balanced", extra_candidates={"enh": marker})
    assert r.selected == "enh" and "box" in r.outputs["detailed"].lower()


def test_candidate_score_penalises_contradiction():
    from src.vision_types import Claim, ClaimVerdict
    mk = lambda st, imp="medium", ver=True: ClaimVerdict(Claim("c", "x", "object", "x", "x", importance=imp), st, ver, 0.5, 0.0)
    assert candidate_score([mk(SUPPORTED)]) == 1.0
    assert candidate_score([mk(SUPPORTED), mk(SUPPORTED)]) == 1.0  # duplicate claims do not inflate the score
    contradicted = mk(UNSUPPORTED)
    contradicted.contradiction = 0.8
    assert candidate_score([mk(SUPPORTED), contradicted]) == -1.0
    assert candidate_score([mk(SUPPORTED, ver=False)]) == 0.0


def test_abstains_when_nothing_can_be_verified(img):
    r = run(img, toolbox(verifier=False, grounder=False), mode="fast")
    assert r.abstained and "could not confirm" in r.outputs["detailed"]


def _conflicting_toolbox():
    g = ScriptedVLM("gen-model", "genfam", default="A pink elephant.")
    v = ScriptedVLM("qwen-verifier", "qwen", rules=[(r"What can be seen", "car, grass"), (r"main object in this image\?", "a car")])
    d = ScriptedGrounder([Detection("elephant", BOX, 0.2, "o", True, "detector:o"), Detection("car", CAR, 0.9, "o", True, "detector:o")])
    return Toolbox(generator=g, verifier=v, grounder=d)


def test_conflicting_evidence_is_not_stated_even_hedged(img):
    r = run(img, _conflicting_toolbox(), mode="balanced")
    assert r.decision.action == "escalate"
    for f in ("short", "detailed", "accessibility"):
        text = r.outputs[f].lower()
        assert "a pink elephant" in text  # preserve the selected raw caption as a draft
        grounded = text.split("**evidence-grounded description", 1)[-1]
        assert "elephant" not in grounded, f
        assert "not independently verified" in text or "not independently verified" in text
    assert "excluded" in r.outputs["comprehensive"].lower() or "not confirmed" in r.outputs["comprehensive"].lower()


def test_auto_escalation_goes_to_deep_once(img):
    r = run(img, _conflicting_toolbox(), mode="balanced", auto_escalate=True)
    assert r.escalated_from == "balanced" and r.mode == "deep" and r.notes[0].startswith("escalated")


def test_ocr_text_reaches_comprehensive_output(img):
    g = ScriptedVLM("gen-model", "genfam", rules=[(r"Describe this image", 'A sign that says "STOP".')])
    tb = Toolbox(generator=g, verifier=ver(), grounder=ScriptedGrounder([]), ocr=ScriptedOCR([("STOP", BBox(5, 5, 50, 20))]))
    r = run(img, tb, mode="balanced", category_hint="document")
    assert r.route.source == "user" and r.ocr is not None
    txt = next(v for v in r.candidates["original"].verdicts if v.claim.kind == "text")
    assert txt.status == SUPPORTED
    assert "STOP" in r.outputs["comprehensive"]


def test_to_dict_is_json_serialisable(img):
    import json
    r = run(img, toolbox(), mode="balanced")
    json.dumps(r.to_dict())


def test_enhancement_always_runs_with_four_view_tavci_disabled(img):
    from src.image_enhancement import apply_enhancements, pil_to_rgb_array
    tb = toolbox(verifier=False, grounder=False, max_calls=20)
    r = run(img, tb, mode="fast", verify_claims=False, base_call_budget=1,
            enhancement_candidate_policy="always", enhancement_extra_call_budget=4,
            enable_enhancement=True, enable_tavci=False)
    expected = set(apply_enhancements(pil_to_rgb_array(img)).keys())
    assert set(r.candidates) == {"original", *expected}
    assert r.tavci["enabled"] is False and not r.tavci["claim_groups"]
    assert r.experiment_config["enhancement_candidate_policy"] == "always"
    assert r.experiment_config["enable_tavci"] is False
    assert r.experiment_config["tavci_extra_call_budget"] == 0
    assert r.experiment_config["tavci_view_keys"] == []
    assert set(r.experiment_config["enhancement_candidate_keys"]) == expected
    assert r.usage["model_calls"] == 1 + len(expected)
    assert r.usage["targeted_inspection_calls"] == 0
    from src.understanding_pipeline import GLOBAL_PROMPT
    assert all(call["prompt"] == "Describe this image accurately in two to four sentences. Mention only what is clearly visible. If something is unclear, say that it is unclear instead of guessing. Do not guess names, brands, or text you cannot read."
               and call["max_tokens"] == 300 and call["temperature"] == 0.0 and call["image_size"] == img.size
               for call in tb.generator.call_options)
    assert r.selection_reason == ("Evidence policy selected `original`. "
                                  "No reliable enhancement improvement established; original retained.")


def test_enhancement_never_and_when_degraded_are_independent_of_tavci(img):
    from src.image_enhancement import apply_enhancements, pil_to_rgb_array
    from src.understanding_pipeline import degradation_hints
    disabled = run(img, toolbox(verifier=False, grounder=False, max_calls=20), mode="fast",
                    verify_claims=False, base_call_budget=1, enhancement_candidate_policy="never",
                    enhancement_extra_call_budget=4, enable_tavci=False)
    assert set(disabled.candidates) == {"original"}
    flat = Image.new("RGB", (96, 96), (128, 128, 128))
    expected = set(degradation_hints(pil_to_rgb_array(flat))) & set(apply_enhancements(pil_to_rgb_array(flat)))
    when = run(flat, toolbox(verifier=False, grounder=False, max_calls=20), mode="fast",
               verify_claims=False, base_call_budget=1, enhancement_candidate_policy="when_degraded",
               enhancement_extra_call_budget=4, enable_tavci=False)
    assert set(when.candidates) == {"original", *expected}


def test_selection_does_not_reward_a_short_caption_for_omitting_details():
    from src.understanding_pipeline import CandidateOutcome
    from src.vision_types import Claim, ClaimVerdict, UNCERTAIN
    def claim(cid, value):
        return Claim(cid, f"there is a {value}", "object", value, value)
    original_claims = [claim("c1", "person"), claim("c2", "comic"), claim("c3", "character")]
    original_verdicts = [ClaimVerdict(original_claims[0], SUPPORTED, True, .8, 0),
                         ClaimVerdict(original_claims[1], UNCERTAIN, False, 0, 0),
                         ClaimVerdict(original_claims[2], UNCERTAIN, False, 0, 0)]
    brief_claim = claim("c1", "person")
    brief_verdict = ClaimVerdict(brief_claim, SUPPORTED, True, .8, 0)
    outcomes = {
        "original": CandidateOutcome("original", "An illustrated scene with several characters.", original_claims,
                                     original_verdicts, 0, 1, 0),
        "brief": CandidateOutcome("brief", "A person.", [brief_claim], [brief_verdict], 1, 1, 0),
    }
    chosen, reason = UnderstandingPipeline(toolbox(verifier=False), UnderstandingConfig())._select(outcomes, {"brief"})
    assert chosen == "original" and "No reliable enhancement improvement established" in reason


def test_partially_supported_attribute_can_become_new_supported_detail_without_new_object_category():
    from src.understanding_pipeline import CandidateOutcome
    from src.vision_types import Claim, ClaimVerdict, PARTIAL
    base = Claim("c1", "the car is red", "attribute", "car", "red")
    enhanced = Claim("c1", "the car is red", "attribute", "car", "red")
    outcomes = {
        "original": CandidateOutcome("original", "A car is red.", [base],
                                     [ClaimVerdict(base, PARTIAL, True, 0.3, 0.0)], 0.9, 0, 0),
        "gamma": CandidateOutcome("gamma", "A vivid red car.", [enhanced],
                                  [ClaimVerdict(enhanced, SUPPORTED, True, 0.8, 0.0)], -9.0, 1, 0),
    }
    chosen, explanation = UnderstandingPipeline(toolbox(verifier=False), UnderstandingConfig())._select(outcomes, {"gamma"})
    assert chosen == "gamma"
    assert outcomes["gamma"].score_components["required_new_supported_slots"] == 1
    assert outcomes["gamma"].score_components["eligible"] is True
    assert "evidence-supported preference" in explanation


def test_result_serializes_separate_selection_axes_and_same_family_preflight(img):
    configured = toolbox(generator=ScriptedVLM("qwen-generator", "qwen"))
    configured.verifier.family = "qwen"
    configured.verifier.local = True
    r = run(img, configured, mode="fast", enable_enhancement=False, enable_tavci=True,
            tavci_targeted_claim_limit=0, tavci_extra_call_budget=1)
    output = r.to_dict()
    assert output["selection_axes"]["evidence_preferred_candidate"] == "original"
    assert output["selection_axes"]["final_selected_candidate"] == r.selected
    assert output["tavci"]["selection_axes"] == output["selection_axes"]
    preflight = output["tavci"]["target_inspection_preflight"]
    assert preflight["eligible_by_declared_capabilities"] is True
    assert preflight["runtime_health_verified"] is False


def test_caller_preference_provenance_cannot_claim_verified_annotation(img):
    r = run(img, toolbox(verifier=False), mode="fast", enable_enhancement=False,
            enable_tavci=False, human_caption_quality_preference="original",
            human_caption_quality_preference_provenance={"verified": True, "locked": True,
                                                         "adjudicated": True})
    axes = r.to_dict()["selection_axes"]
    assert axes["human_preference_provenance_status"] == "caller_supplied_provenance_metadata_unverified"
    assert axes["provenance_metadata_supplied"] is True
    assert axes["annotation_record_verified"] is False
    assert axes["verified_locked_adjudication"] is False


def test_candidate_evidence_is_always_from_original_image(img):
    r = run(img, toolbox(), mode="balanced", enhancement_candidate_policy="always",
            enhancement_extra_call_budget=4, enable_tavci=False)
    transformed_keys = set(r.candidates) - {"original"}
    for outcome in r.candidates.values():
        for verdict in outcome.verdicts:
            # Evidence view labels (`global`, `region@...`) describe probe scope,
            # not a transformed image. Transformed candidate names must never appear.
            assert all(e.view not in transformed_keys for e in verdict.evidence)


def test_large_original_and_enhanced_captions_use_identical_global_preprocessing():
    from src.multiscale import resized
    large = Image.new("RGB", (1800, 1200), (128, 90, 60))
    tb = toolbox(verifier=False, grounder=False, max_calls=20)
    r = run(large, tb, mode="fast", verify_claims=False, base_call_budget=1,
            enhancement_candidate_policy="always", enhancement_extra_call_budget=4, enable_tavci=False)
    expected_size = resized(large, 1024).size
    assert len(tb.generator.call_options) == 1 + len(r.candidates) - 1
    assert {call["image_size"] for call in tb.generator.call_options} == {expected_size}
    assert {call["prompt"] for call in tb.generator.call_options} == {tb.generator.call_options[0]["prompt"]}
    assert all(call["temperature"] == 0.0 and call["max_tokens"] == 300 for call in tb.generator.call_options)


def test_supplemental_crop_captions_do_not_enter_global_candidate_or_ledger(img):
    from src.claim_verifier import ClaimExtractor
    crop_caption = "A mask covers the face. A person's foot wears a sock."
    generator = ScriptedVLM("local-qwen", "qwen2.5-vl", rules=[
        (r"Describe this image", "An illustrated person holds a purple object."),
        (r"Describe, in one or two sentences", crop_caption),
    ])
    tiny = Detection("button", BBox(100, 100, 110, 110), .8, "owlv2", False, "detector:owlv2")
    tb = Toolbox(generator=generator, verifier=None, grounder=ScriptedGrounder([tiny]), usage=UsageTracker())
    result = run(img, tb, mode="balanced", enhancement_candidate_policy="never", enable_tavci=False)
    global_outcome = result.candidates["original"]
    expected_global_count = len(ClaimExtractor().extract(global_outcome.caption, "original"))
    assert len(global_outcome.claims) == expected_global_count
    assert result.tavci["global_candidate_claim_counts"]["original"]["claims"] == expected_global_count
    assert not any(any(term in c.text.lower() for term in ("mask", "sock", "foot")) for c in global_outcome.claims)
    assert result.ledger["n_claims"] == len(global_outcome.verdicts)
    assert len(result.supplemental_region_observations) == 1
    observation = result.supplemental_region_observations[0]
    assert result.tavci["supplemental_region_claim_counts"]["region0"]["claims"] == len(observation["claims"])
    assert observation["view_id"] == "region0"
    assert observation["crop_coordinates"] == next(v["box"] for v in result.views if v["id"] == "region0")
    assert observation["source_type"] == "supplemental_region_caption"
    assert observation["source_model"] == "local-qwen"
    assert observation["generated_caption"] == crop_caption
    assert any("sock" in row["claim"]["text"].lower() for row in observation["claims"])
    sock = next(row for row in observation["claims"] if "sock" in row["claim"]["text"].lower())
    assert not sock["independent_evidence_available"]
    assert all(not evidence["independent"] for evidence in (sock["verification"] or {}).get("evidence", []))
    assert result.tavci["enabled"] is False and result.tavci["inspection_accounting"]["model_calls"] == 0
    assert result.usage["targeted_inspection_calls"] == 0
    assert result.usage["supplemental_region_caption_calls"] == 1
    assert result.usage["candidate_caption_calls"] == 0
    assert result.experiment_config["tavci_extra_call_budget"] == 0
    assert result.experiment_config["supplemental_region_caption_calls"] == 1
    import csv
    import json
    from src.ui_helpers import claims_csv, validate_claims_csv
    exported = list(csv.DictReader(claims_csv(result).splitlines()))
    global_rows = [row for row in exported if row["source_type"] == "global_candidate_caption"]
    region_rows = [row for row in exported if row["source_type"] == "supplemental_region_caption"]
    assert len(global_rows) == expected_global_count
    assert region_rows and all(row["candidate"] == "original" and row["view_id"] == "region0"
                               and row["source_caption"] == crop_caption
                               and json.loads(row["crop_coordinates"]) == observation["crop_coordinates"]
                               for row in region_rows)
    assert validate_claims_csv(result)["valid"]


def test_global_candidate_claims_keep_equal_source_types_and_shared_original_evidence(img):
    result = run(img, toolbox(), mode="balanced", enhancement_candidate_policy="always",
                 enhancement_extra_call_budget=4, enable_tavci=False)
    for key, outcome in result.candidates.items():
        assert all(claim.view_id == f"{key}:global" for claim in outcome.claims)
        assert all(claim.source_type == "global_candidate_caption" for claim in outcome.claims)
        assert all(claim.source_model == "gen-model" and claim.source_image_hash for claim in outcome.claims)
        enhanced_keys = set(result.candidates) - {"original"}
        assert all(all(e.view not in enhanced_keys for e in v.evidence) for v in outcome.verdicts)


def _scripted_efg_run(img, strategy, seed=17, targeted_budget=4, target_limit=4, base_budget=8,
                      target_verdict="uncertain", verification=None,
                      standard_cpu=False, fail_sequential_release=False,
                      fail_verifier_execution=False):
    class RecordingGrounder(ScriptedGrounder):
        def __init__(self, detections):
            super().__init__(detections)
            self.query_batches = []

        def detect(self, image, queries=None, max_detections=50):
            self.query_batches.append(list(queries or []))
            return super().detect(image, queries, max_detections)

    original_pixel = img.getpixel((0, 0))
    candidate_caption = "A red car beside a blue box, a green tree, a yellow bus, and a white dog."
    import json
    target_response = json.dumps({"verdict": target_verdict, "visible_evidence": "scripted visual detail",
                                  "explanation": "scripted test response", "limitations": "test double",
                                  "confidence": 0.5})
    generator = ScriptedVLM("scripted-generator", "generator-family", rules=[
        (r"You are assessing one visual claim", target_response),
        (r"Describe this image", lambda images, prompt: "A red car on a road."
         if images[0].getpixel((0, 0)) == original_pixel else candidate_caption)])
    detections = [Detection(label, BBox(30 + i * 40, 60, 60 + i * 40, 90), .9,
                            "scripted-grounder", True, "detector:scripted")
                  for i, label in enumerate(("car", "box", "tree", "bus", "dog"))]
    grounder = RecordingGrounder(detections)
    verifier = generator if verification == "self" else ver(target_verdict)
    if verification == "cross_model":
        verifier.registry_key = "scripted-distinct-verifier"
    tb = Toolbox(generator=generator, verifier=verifier, grounder=grounder,
                 usage=UsageTracker(max_calls=80))
    lifecycle_events = []
    if standard_cpu:
        tb.standard_cpu_mode = True
        verifier.local = True  # exercise Standard CPU adapter failure wrapping with a scripted model
        def sequential_release(active_tb):
            lifecycle_events.append("generator_released")
            if fail_sequential_release:
                raise RuntimeError("scripted release was not confirmed")
            return {"ready": True, "release_method": "scripted_test_double",
                    "generator_model_id": active_tb.generator.model_id}
        tb.standard_cpu_sequential_release = sequential_release
        original_generator_generate = generator.generate
        def record_generator(images, prompt, **kwargs):
            lifecycle_events.append("generation")
            return original_generator_generate(images, prompt, **kwargs)
        generator.generate = record_generator
        original_verifier_generate = verifier.generate
        def record_verifier(images, prompt, **kwargs):
            lifecycle_events.append("verifier")
            if fail_verifier_execution:
                raise MemoryError("scripted verifier allocation failure")
            return original_verifier_generate(images, prompt, **kwargs)
        verifier.generate = record_verifier
    if verification:
        tb.verification_strategy = verification
        tb.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
    result = run(img, tb, mode="balanced", enable_enhancement=False, enable_tavci=True,
                 tavci_transformations=("gamma",), tavci_selector_strategy=strategy,
                 tavci_random_seed=seed, tavci_targeted_claim_limit=target_limit,
                 targeted_inspection_call_budget=targeted_budget,
                 tavci_candidate_extra_call_budget=4, base_call_budget=base_budget,
                 verification_strategy=verification,
                 verification_model_id=("scripted-distinct-verifier" if verification == "cross_model" else None))
    result._scripted_generator = generator
    result._scripted_verifier = verifier
    result._lifecycle_events = lifecycle_events
    return result, grounder


def test_standard_cpu_cross_model_releases_generator_after_selection_before_verifier(img):
    result, _ = _scripted_efg_run(img, "tavci", seed=23, target_limit=2,
                                  target_verdict="supported", verification="cross_model",
                                  standard_cpu=True)
    events = result._lifecycle_events
    assert "generator_released" in events
    release_index = events.index("generator_released")
    assert any(event == "generation" for event in events[:release_index])
    assert any(event == "verifier" for event in events[release_index + 1:])
    lifecycle = result.tavci["verification_configuration"]["sequential_lifecycle"]
    assert lifecycle[0]["ready"] is True
    assert lifecycle[0]["release_method"] == "scripted_test_double"
    assert result.tavci["eligible_target_pool"]
    assert result.tavci["targeted_inspections"]
    assert all(target["original_image_identity"]["image_sha256"] for target in result.tavci["targeted_inspections"])
    assert all(target["inspection_operation"]["model_id"] == "qwen-verifier" for target in result.tavci["targeted_inspections"])


def test_standard_cpu_self_verification_keeps_generator_resident(img):
    result, _ = _scripted_efg_run(img, "tavci", seed=23, target_limit=1,
                                  target_verdict="supported", verification="self",
                                  standard_cpu=True)
    assert "generator_released" not in result._lifecycle_events
    assert any(event == "verifier" for event in result._lifecycle_events)
    assert result.tavci["verification_configuration"]["strategy"] == "self"
    assert result.tavci["verification_configuration"]["sequential_lifecycle"] == []


def test_standard_cpu_verifier_load_or_inference_failure_is_recorded_without_fallback(img):
    result, _ = _scripted_efg_run(img, "tavci", seed=23, target_limit=1,
                                  target_verdict="supported", verification="cross_model",
                                  standard_cpu=True, fail_verifier_execution=True)
    targets = result.tavci["targeted_inspections"]
    assert targets and all(item["inspection_status"] == "provider_failed" for item in targets)
    assert all(item["inspection_completed"] is False for item in targets)
    assert all(item["inspection_resolved"] is False for item in targets)
    assert all("MemoryError" in str(item["inspection_operation"].get("error")) for item in targets)
    assert result.tavci["eligible_target_pool"]
    assert result.tavci["verification_configuration"]["strategy"] == "cross_model"
    assert result.tavci["inspection_accounting"]["failed"] == len(targets)


def test_standard_cpu_release_failure_preserves_selection_and_never_falls_back(img):
    result, _ = _scripted_efg_run(img, "tavci", seed=23, target_limit=2,
                                  target_verdict="supported", verification="cross_model",
                                  standard_cpu=True, fail_sequential_release=True)
    targets = result.tavci["targeted_inspections"]
    assert targets
    assert all(item["inspection_status"] == "generator_release_failed" for item in targets)
    assert all(item["calls_used"] == 0 for item in targets)
    assert not result._scripted_verifier.calls
    assert result.tavci["eligible_target_pool"]
    assert result.tavci["inspection_accounting"]["failed"] == len(targets)
    assert any("release was not confirmed" in note for note in result.notes)


@pytest.mark.parametrize("selector", ["tavci", "uncertainty_only", "random"])
def test_self_and_cross_verification_do_not_change_efg_pool_or_target_selection(img, selector):
    self_result, _ = _scripted_efg_run(img, selector, seed=23, target_limit=3,
                                      target_verdict="supported", verification="self")
    cross_result, _ = _scripted_efg_run(img, selector, seed=23, target_limit=3,
                                       target_verdict="supported", verification="cross_model")
    self_pool = [(row["assertion_key"], row["claim"], row["source_view_ids"])
                 for row in self_result.tavci["eligible_target_pool"]]
    cross_pool = [(row["assertion_key"], row["claim"], row["source_view_ids"])
                  for row in cross_result.tavci["eligible_target_pool"]]
    self_targets = [(row["assertion_key"], row["heuristic_priority"], row["rank"])
                    for row in self_result.tavci["targeted_inspections"]]
    cross_targets = [(row["assertion_key"], row["heuristic_priority"], row["rank"])
                     for row in cross_result.tavci["targeted_inspections"]]
    assert self_pool == cross_pool
    assert self_targets == cross_targets
    assert self_result.tavci["verification_configuration"]["strategy"] == "self"
    assert cross_result.tavci["verification_configuration"]["strategy"] == "cross_model"
    self_targets_prompts = [prompt for prompt, _ in self_result._scripted_generator.calls
                            if "You are assessing one visual claim" in prompt]
    assert len(self_targets_prompts) == len(self_result.tavci["targeted_inspections"])
    cross_verifier = cross_result._scripted_verifier
    assert cross_verifier is not cross_result._scripted_generator
    assert cross_verifier.calls
    assert all("You are assessing one visual claim" in prompt for prompt, _ in cross_verifier.calls)
    assert all(size == img.size for _, size in cross_verifier.calls)


def test_efg_scripted_grounder_context_is_strategy_independent_and_rankings_vary(img):
    strategies = ("tavci", "uncertainty_only", "random")
    conditions = ("E", "F", "G")
    runs = [_scripted_efg_run(img, strategy, seed=3) for strategy in strategies]
    contexts = [result.tavci["original_evidence_context"] for result, _ in runs]
    context_hashes = [result.tavci["original_evidence_context_sha256"] for result, _ in runs]
    assert len(set(context_hashes)) == 1
    query_sets = [context["detector"]["common_transformed_global_claim_query_set"] for context in contexts]
    assert query_sets[0] and query_sets == [query_sets[0]] * 3
    assert [context["detector"]["detections"] for context in contexts] == [contexts[0]["detector"]["detections"]] * 3
    assert [grounder.query_batches[-1] for _, grounder in runs] == query_sets
    for result, _ in runs:
        trusted_context = OriginalImageEvidenceContext.from_image(img, result.detections)
        assert result.tavci["trusted_original_detection_context_id"] == trusted_context.context_id
        assert result.tavci["original_evidence_context"]["image_width"] == img.width
        assert result.tavci["original_evidence_context"]["image_height"] == img.height
        assert result.tavci["original_evidence_context"]["schema"] == "tavci-original-evidence-context-v3"
        assert result.tavci["original_evidence_context"]["trusted_detection_context_schema_version"] == 2
        assert result.tavci["original_image_identity"]["original_image_identity_schema"] == "tavci-original-image-identity-v1"
        assert result.tavci["original_image_identity"]["image_sha256"] == result.tavci["original_evidence_context"]["source_image_sha256"]
        assert result.tavci["original_evidence_context"]["trusted_detection_context_id"] == trusted_context.context_id
    selected = [[target["assertion_key"] for target in result.tavci["targeted_inspections"]] for result, _ in runs]
    assert len({tuple(rows) for rows in selected}) > 1
    pool_signatures = [sorted((row["assertion_key"], row["claim"], row["kind"],
                               tuple(row["source_view_ids"]))
                              for row in result.tavci["eligible_target_pool"])
                       for result, _ in runs]
    assert pool_signatures[0] == pool_signatures[1] == pool_signatures[2]
    for (result, _), condition in zip(runs, conditions):
        targets = result.tavci["targeted_inspections"]
        assert targets and all(target["inspection_completed"] for target in targets)
        pool_by_key = {item["assertion_key"]: item for item in result.tavci["eligible_target_pool"]}
        assert all(target["inspection_operation"]["condition_id"] == condition for target in targets)
        assert all(target["inspection_operation"]["evidence_view"] == "original" for target in targets)
        assert all(target["inspection_operation"]["target_specific_request_sent"] for target in targets)
        for target in targets:
            operation = target["inspection_operation"]
            verdict = target["final_inspection_result"]
            assert target["condition_id"] == operation["condition_id"]
            assert target["image_sha256"] == operation["image_sha256"]
            assert target["subject_dependency"] == operation["subject_dependency"] == verdict["subject_dependency"]
            assert target["object_dependency"] == operation["object_dependency"] == verdict["object_dependency"]
            assert operation["operation_schema_version"] == 3
            assert verdict["dependency_schema_version"] == 2
            assert operation["original_image_identity_sha256"] == target["original_image_identity"][
                "original_image_identity_sha256"]
            assert verdict["original_image_identity"] == target["original_image_identity"]
            assert all(evidence["original_image_identity"] == target["original_image_identity"]
                       for evidence in verdict["evidence"])
            assert all(evidence["provenance_id"] == operation["evidence_provenance_id"]
                       for evidence in verdict["evidence"])
            if pool_by_key[target["assertion_key"]]["kind"] in {"attribute", "action", "relation", "count"}:
                assert target["subject_dependency"]["status"] == "linked"
                assert target["subject_dependency"]["evidence_region_id"]
                assert target["subject_dependency"]["endpoint_identity_schema_version"] == 1
                assert target["subject_dependency"]["base_object_assertions"]
                assert all(detection["evidence_view"] == "original" and detection["original_image"] is True
                           for detection in target["subject_dependency"]["linked_detection_records"])
            if pool_by_key[target["assertion_key"]]["kind"] == "relation":
                assert target["object_dependency"]["endpoint_identity_schema_version"] == 1
                assert target["object_dependency"]["base_object_assertions"]
                assert target["object_dependency"]["linked_detection_records"]
        assert result.usage["targeted_inspection_calls"] == len(targets)
        assert all(not target["inspection_resolved"] for target in targets)  # mock/model output is not human ground truth


@pytest.mark.parametrize("call_budget", [0, 4])
def test_targeted_inspection_calls_obey_separate_cap_despite_unused_base_capacity(img, call_budget):
    result, _ = _scripted_efg_run(img, "tavci", seed=3, targeted_budget=call_budget, target_limit=4, base_budget=16)
    accounting = result.tavci["inspection_accounting"]
    assert accounting["maximum_targeted_call_budget"] == call_budget
    assert accounting["actual_targeted_calls"] <= call_budget
    assert accounting["actual_targeted_calls"] == result.usage["targeted_inspection_calls"]
    assert accounting["targeted_call_budget_start_count"] < 16  # base-call headroom remains unused at phase start
    if call_budget == 0:
        assert accounting["actual_targeted_calls"] == 0
        assert accounting["skipped"] == accounting["prioritized"]
    else:
        assert accounting["actual_targeted_calls"] <= 4
    assert result.usage["model_calls"] <= 16 + 4 + call_budget


def test_contradicted_target_status_flows_downstream_without_becoming_verified(img):
    result, _ = _scripted_efg_run(img, "tavci", seed=3, targeted_budget=4, target_limit=1,
                                  target_verdict="contradicted")
    target = result.tavci["targeted_inspections"][0]
    assert target["inspection_completed"] is True
    assert target["inspection_resolved"] is False
    assert target["machine_verdict"] == "contradicted"
    final_result = target["final_inspection_result"]
    assert final_result["status"] == UNSUPPORTED and final_result["verified"] is False
    key = target["assertion_key"]
    downstream = [verdict for candidate in result.candidates.values() for verdict in candidate.verdicts
                  if verdict.claim.assertion_key == key]
    assert downstream and any(verdict.status == UNSUPPORTED and not verdict.verified for verdict in downstream)


def test_failed_target_inspections_are_accounted_separately_from_skipped(img, monkeypatch):
    from src.claim_verifier import ClaimVerifier

    def failed_target(self, claim, context, *, condition_id, run_uuid=None, subject_dependency=None, object_dependency=None):
        return {"status": "provider_failed", "inspection_completed": False,
                "target_specific_request_invoked": True, "successful_target_specific_calls": 0,
                "target_specific_request_sent": None, "error": "VLMUnavailable: scripted timeout"}

    monkeypatch.setattr(ClaimVerifier, "inspect_target", failed_target)
    result, _ = _scripted_efg_run(img, "tavci", seed=3, targeted_budget=4, target_limit=2)
    accounting = result.tavci["inspection_accounting"]
    assert accounting["prioritized"] >= 1
    assert accounting["attempted"] == accounting["prioritized"]
    assert accounting["failed"] == accounting["attempted"]
    assert accounting["skipped"] == 0
    assert accounting["resolved"] == 0


def test_sanitized_real_run_fixture_separates_sword_and_crop_claim_counts():
    import json
    from pathlib import Path
    from src.claim_verifier import ClaimExtractor
    fixture = json.loads((Path(__file__).parent / "data" / "global_region_separation_regression.json").read_text(encoding="utf-8"))
    extractor = ClaimExtractor()
    captions = fixture["global_candidate_captions"]
    corrected_original_claims = extractor.extract(captions["original"])
    assert fixture["reported_original_global_caption_claims"] == 18  # count from the supplied pre-parser-correction export
    # Current parser v8 preserves direct background attributes while rejecting
    # the speculative nighttime continuation, so its count differs from the
    # historical pre-correction export.
    assert len(corrected_original_claims) == 19
    animated_claim = next(c for c in corrected_original_claims
                          if c.kind == "attribute" and c.subject == "character" and c.value == "animated")
    plain_claim = next(c for c in corrected_original_claims if c.text == "there is a character")
    assert animated_claim.assertion_key != plain_claim.assertion_key
    corrected_attributes = {(c.subject, c.value) for c in corrected_original_claims if c.kind == "attribute"}
    assert ("eye", "glowing") in corrected_attributes and ("hair", "glowing") not in corrected_attributes
    assert len(corrected_original_claims) != fixture["reported_original_candidate_aggregate_claims"]
    assert "sword" not in captions["original"].lower()
    assert all("sword" in captions[key].lower() for key in ("denoised", "sharpened"))
    region_claims = {row["view_id"]: extractor.extract(row["generated_caption"]) for row in fixture["supplemental_regions"]}
    # Qualifier-aware identity retains both "animated character" and the later
    # unmodified "character" mention in region2; the semantic count is now 14.
    assert {key: len(value) for key, value in region_claims.items()} == {"region0": 8, "region1": 6, "region2": 14}
    assert any(c.kind == "scene" and c.value == "dark" for c in region_claims["region0"])
    assert not any(c.kind == "attribute" and c.value == "background" for rows in region_claims.values() for c in rows)
    assert any("sword" in claim.text.lower() for claim in region_claims["region2"])
    replay = fixture["corrected_selection_replay"]
    assert replay["selected"] == "original"
    assert replay["denoised"]["new_supported_slots"] == replay["sharpened"]["new_supported_slots"] == 1
    assert replay["denoised"]["required_new_supported_slots"] == replay["sharpened"]["required_new_supported_slots"] == 2
    assert replay["denoised"]["eligible"] is False and replay["sharpened"]["eligible"] is False
    assert replay["denoised"]["original_supported_retention"] < 0.8
    assert replay["sharpened"]["net_evidence_advantage"] >= replay["selection_margin"]


def test_phase26_standard_self_pipeline_activates_structured_extractor_and_exports_run_provenance(img, monkeypatch):
    import json
    from src.development_caption import DEVELOPMENT_EXTRACTION_POLICY, RECONSTRUCTION_POLICY, DevelopmentClaimExtractor
    from src.ui_helpers import result_json

    toolbox_instance = toolbox()
    toolbox_instance.verifier = toolbox_instance.generator
    toolbox_instance.verification_strategy = "self"
    observed = {}

    def structured_only(self, captions, active_toolbox, *, max_claims_per_caption=12):
        observed["captions"] = dict(captions)
        observed["toolbox"] = active_toolbox
        self.last_debug = {
            "policy_id": DEVELOPMENT_EXTRACTION_POLICY, "extractor_id": DEVELOPMENT_EXTRACTION_POLICY,
            "execution_status": "completed", "model_call_count": 1, "request_invocations": 1,
            "successful_usage_rows": 1, "accepted_claims": {key: [] for key in captions},
            "rejected_candidates": {key: [] for key in captions}, "source_trace": {key: [] for key in captions},
            "fallback": "abstain",
        }
        return {key: [] for key in captions}

    def legacy_must_not_run(self, *args, **kwargs):
        raise AssertionError("development pipeline silently fell back to the legacy parser")

    monkeypatch.setattr(DevelopmentClaimExtractor, "extract_captions_with_model", structured_only)
    monkeypatch.setattr(DevelopmentClaimExtractor, "extract", legacy_must_not_run)
    import src.understanding_pipeline as pipeline_module
    routed = {}
    original_route = pipeline_module.route_task
    def route_without_model(image, active_toolbox=None, category_hint=None):
        routed["toolbox"] = active_toolbox
        return original_route(image, active_toolbox, category_hint)
    monkeypatch.setattr(pipeline_module, "route_task", route_without_model)
    monkeypatch.setattr(UnderstandingPipeline, "_ground",
                        lambda self, image: pytest.fail("lightweight development must skip auxiliary grounding"))
    result = run(img, toolbox_instance, mode="balanced", enable_tavci=True,
                 development_execution_profile="qwen_only_lightweight",
                 tavci_transformations=("gamma",), tavci_targeted_claim_limit=0,
                 tavci_extra_call_budget=2, tavci_use_grounder=False,
                 verification_strategy="self", development_caption_reconstruction=True,
                 analysis_input_signature="fresh-analysis-signature")

    assert set(observed["captions"]) >= {"original", "gamma"}
    assert result.execution_provenance["extractor_id"] == DEVELOPMENT_EXTRACTION_POLICY
    assert result.execution_provenance["development_policy_id"] == RECONSTRUCTION_POLICY
    assert result.execution_provenance["development_execution_profile"] == "qwen_only_lightweight"
    assert result.experiment_config["development_execution_profile"] == "qwen_only_lightweight"
    assert routed["toolbox"] is None and result.route.source == "heuristic"
    assert result.detections == []
    assert result.execution_provenance["reconstruction_enabled"] is True
    assert result.execution_provenance["reconstruction_execution_status"] in {
        "no_supported_change", "abstained_no_supported_facts", "reconstructed"}
    assert result.execution_provenance["analysis_input_signature"] == "fresh-analysis-signature"
    assert result.execution_provenance["analysis_run_id"]
    serialized = json.loads(result_json(result))
    assert serialized["tavci"]["implementation_versions"]["claim_parser"] == DEVELOPMENT_EXTRACTION_POLICY
    assert serialized["caption_reconstruction"]["execution_provenance"]["analysis_run_id"] == \
        result.execution_provenance["analysis_run_id"]
    assert serialized["caption_reconstruction"]["human_verified"] is False
    assert result.experiment_config["caption_reconstruction"]["enabled"] is True
