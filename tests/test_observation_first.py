import json

import pytest
from PIL import Image

from src.claim_verifier import ClaimVerifier, InspectionContext
from src.observation_first import (
    OBSERVATION_FIRST_PROMPT_VERSION,
    compare_observation_with_claim,
    neutral_probe_for_claim,
)
from src.toolbox import Toolbox
from src.usage import UsageTracker
from src.vision_types import (
    Claim,
    K_ATTRIBUTE,
    K_COUNT,
    K_RELATION,
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    VLMResponse,
    target_operation_sha256,
)
from src.vision_models import VisionLanguageModel


class _ObservationModel(VisionLanguageModel):
    provider = "llama.cpp-local"
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    family = "qwen"
    local = True
    remote = False
    simulated = False
    capabilities = frozenset({"caption", "vqa", "json"})
    revision = "fixture-revision"
    checkpoint_identity = {"model_id": model_id, "revision": revision}

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature):
        self.calls.append({"images": list(images), "prompt": prompt,
                           "json_mode": json_mode, "max_tokens": max_tokens})
        raw = prompt.split("Observation questions JSON:\n", 1)[1]
        requests = json.loads(raw)
        rows = []
        for row in requests:
            answer = self.answers[row["request_id"]]
            rows.append({"request_id": row["request_id"], **answer})
        return VLMResponse(json.dumps({"observations": rows}), self.model_id,
                           self.provider, latency_ms=11.0, input_tokens=20,
                           output_tokens=15, simulated=False, remote=False,
                           family=self.family)


def _target_claims():
    return [
        Claim("red-circle", "The circle is red.", K_ATTRIBUTE, "circle", "red",
              property_name="color"),
        Claim("blue-circle", "The circle is blue.", K_ATTRIBUTE, "circle", "blue",
              property_name="color"),
        Claim("three-shapes", "There are three shapes.", K_COUNT, "shapes", "3"),
        Claim("four-shapes", "There are four shapes.", K_COUNT, "shapes", "4"),
        Claim("circle-left", "The circle is left of the square.", K_RELATION,
              "circle", "left of", "square"),
        Claim("circle-right", "The circle is right of the square.", K_RELATION,
              "circle", "right of", "square"),
    ]


def _answer(value, observation):
    return {"observed_value": value, "visual_observation": observation,
            "uncertainty": "", "confidence": 0.8}


def test_neutral_probe_omits_asserted_color_count_relation_and_text_values():
    claims = _target_claims()
    probes = [neutral_probe_for_claim(claim) for claim in claims]
    assert probes[0] == probes[1] == "What colour is the circle?"
    assert probes[2] == probes[3] == "How many distinct shapes are visible?"
    assert probes[4] == probes[5] == "Where is the circle relative to the square?"
    assert all(value not in probe.casefold() for probe in probes
               for value in ("red", "blue", "three", "four", "left", "right"))

    text_claim = Claim("stop", 'The sign says "STOP".', "text", "sign", "STOP")
    assert "stop" not in neutral_probe_for_claim(text_claim).casefold()


def test_observation_comparator_handles_true_false_and_abstention():
    claims = _target_claims()
    observed = [
        (claims[0], "red", "A red circle is visible."),
        (claims[1], "red", "A red circle is visible."),
        (claims[2], "three", "Three distinct shapes are visible."),
        (claims[3], "three", "Three distinct shapes are visible."),
        (claims[4], "left", "The circle is to the left of the square."),
        (claims[5], "left", "The circle is to the left of the square."),
    ]
    assert [compare_observation_with_claim(*row)[0] for row in observed] == [
        SUPPORTED, UNSUPPORTED, SUPPORTED, UNSUPPORTED, SUPPORTED, UNSUPPORTED]
    assert compare_observation_with_claim(claims[0], "uncertain", "The circle is occluded.")[0] == UNCERTAIN
    assert compare_observation_with_claim(claims[3], "two or three", "Count unclear.")[0] == UNCERTAIN


def test_observation_first_sends_only_neutral_probes_and_records_provenance():
    claims = _target_claims()
    answers = {
        "observation_01": _answer("red", "A red circle is visible."),
        "observation_02": _answer("red", "A red circle is visible."),
        "observation_03": _answer("three", "Three distinct shapes are visible."),
        "observation_04": _answer("three", "Three distinct shapes are visible."),
        "observation_05": _answer("left", "The circle is to the left of the square."),
        "observation_06": _answer("left", "The circle is to the left of the square."),
    }
    model = _ObservationModel(answers)
    usage = UsageTracker(max_calls=4)
    toolbox = Toolbox(generator=model, verifier=model, usage=usage)
    toolbox.verification_strategy = "self"
    image = Image.new("RGB", (120, 80), "white")
    context = InspectionContext(image, detections=[], grounder_ran=False)
    run_uuid = "12345678-1234-4234-8234-123456789abc"

    results = ClaimVerifier(toolbox).inspect_targets_observation_first_batch(
        claims, context, condition_id="DEVELOPMENT_TEST", run_uuid=run_uuid, max_claims=8)

    assert usage.n_calls == 1
    assert len(model.calls) == 1
    call = model.calls[0]
    assert len(call["images"]) == 1 and call["images"][0].size == image.size
    prompt = call["prompt"].casefold()
    assert "red" not in prompt and "blue" not in prompt
    assert "three shapes" not in prompt and "four shapes" not in prompt
    assert all(claim.text.casefold() not in prompt for claim in claims)
    assert "development_test" not in prompt
    assert "observation_01" in prompt and '"claim"' not in prompt
    assert [row["operation"]["machine_verdict"] for row in results] == [
        "supported", "contradicted_unsupported", "supported",
        "contradicted_unsupported", "supported", "contradicted_unsupported"]
    for claim, row in zip(claims, results):
        op = row["operation"]
        assert op["run_uuid"] == run_uuid
        assert op["verification_prompt_version"] == OBSERVATION_FIRST_PROMPT_VERSION
        assert op["assessment_method"] == "neutral_probe_external_comparison"
        assert op["image_sha256"] and op["original_image_identity_sha256"]
        assert op["model_id"] == model.model_id
        assert op["independent"] is False
        assert op["operation_id"] == target_operation_sha256(op)
        assert row["claim_verdict"].verified is False
        assert row["claim_verdict"].claim.assertion_key == claim.assertion_key
        assert row["claim_verdict"].original_image_identity["image_sha256"] == op["image_sha256"]


@pytest.mark.parametrize("bad_row", [
    {"observed_value": "red", "visual_observation": "", "uncertainty": "", "confidence": None},
    {"observed_value": "red", "visual_observation": "visible", "uncertainty": "", "confidence": None,
     "verdict": "supported"},
])
def test_observation_first_rejects_invalid_or_model_verdict_rows(bad_row):
    claim = _target_claims()[0]
    model = _ObservationModel({"observation_01": bad_row})
    toolbox = Toolbox(generator=model, verifier=model, usage=UsageTracker(max_calls=2))
    results = ClaimVerifier(toolbox).inspect_targets_observation_first_batch(
        [claim], InspectionContext(Image.new("RGB", (20, 20), "white"), detections=[]),
        condition_id="DEVELOPMENT_TEST", run_uuid="abcdefab-cdef-4abc-8def-abcdefabcdef")
    assert results[0]["status"] == "invalid_response"
    assert results[0]["claim_verdict"] is None
    assert results[0]["operation"]["inspection_completed"] is False

