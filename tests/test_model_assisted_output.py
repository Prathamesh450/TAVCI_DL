import copy
import hashlib
import json
import uuid
from dataclasses import replace

import pytest
from PIL import Image

from src.model_assisted_output import build_model_assisted_expanded_output as _build_model_assisted_expanded_output
from src.claim_verifier import ClaimVerifier, InspectionContext, TARGET_INSPECTION_PROMPT
from src.output_formats import RenderInput, render
from src.stubs import ScriptedVLM
from src.toolbox import Toolbox
from src.usage import UsageTracker
from src.vision_types import (BBox, Claim, Detection, Evidence, ClaimVerdict, K_ACTION, K_ATTRIBUTE, K_COUNT,
                              K_OBJECT, K_RELATION, OriginalImageEvidenceContext, SUPPORTED, TARGET_OPERATION_V2_FIELDS,
                              TARGET_OPERATION_V3_FIELDS, bbox_geometry_error,
                              original_image_context_sha256, original_image_identity_sha256_from_parts,
                              target_operation_sha256, VLMResponse)
from src.vision_models import VisionLanguageModel


_TEST_ORIGINAL_CONTEXTS = {}


class _AdmissionBatchModel(VisionLanguageModel):
    provider = "llama.cpp-local"
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    family = "qwen"
    local = True
    remote = False
    simulated = False
    capabilities = frozenset({"caption", "vqa", "json"})

    def __init__(self, *, omit_last=False):
        self.revision = "admission-test-revision"
        self.checkpoint_identity = {"model_id": self.model_id, "revision": self.revision}
        self.omit_last = omit_last

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature):
        request_rows = json.loads(prompt.split("Claims JSON:\n", 1)[1])
        response = {"assessments": [{"request_id": row["request_id"], "verdict": "supported",
                     "visible_evidence": "The described object is visibly present.",
                     "reason_for_uncertainty": "", "entity_scope_ambiguity": "",
                     "confidence": 0.7, "region_xyxy": None}
                     for row in (request_rows[:-1] if self.omit_last else request_rows)]}
        return VLMResponse(json.dumps(response), self.model_id, self.provider, latency_ms=2.0,
                           simulated=False, remote=False, family=self.family)


def _make_test_context(detections=(), size=(100, 100)):
    image = Image.new("RGB", size, "white")
    return OriginalImageEvidenceContext.from_image(image, list(detections))


def build_model_assisted_expanded_output(raw_caption, targeted_inspections, *, original_image_context=None):
    """Attach an independently built synthetic detector fixture for legacy unit cases."""
    rows = [targeted_inspections] if isinstance(targeted_inspections, dict) else list(targeted_inspections)
    if original_image_context is None and rows:
        contexts = [_TEST_ORIGINAL_CONTEXTS.get(id(row)) for row in rows]
        if contexts[0] is not None and all(context is not None
                                           and context.context_id == contexts[0].context_id
                                           for context in contexts):
            original_image_context = contexts[0]
    return _build_model_assisted_expanded_output(
        raw_caption, rows, original_image_context=original_image_context)


def _linked_dependency(role, *, endpoint_text=None, region_suffix="a", base_id=None, entity_id=None,
                       base_endpoint_text=None, detection_label=None):
    endpoint_text = endpoint_text or ("person" if role == "subject" else "car")
    base_endpoint_text = base_endpoint_text or endpoint_text
    idx = max(0, ord(region_suffix[0].casefold()) - ord("a"))
    box = BBox(float(idx * 20), 0.0, float(idx * 20 + 10), 10.0)
    detection = Detection(label=detection_label or endpoint_text, box=box, score=0.9,
                          source="synthetic-test", entity_id=entity_id or "")
    detection_row = detection.to_dict()
    base_claim = Claim(f"base-{role}", base_endpoint_text, K_OBJECT, base_endpoint_text, base_endpoint_text,
                       candidate="original", entity_id=entity_id or "")
    base_id = base_claim.record_id
    return {"dependency_schema_version": 2, "endpoint_identity_schema_version": 1,
            "endpoint_role": role, "status": "linked", "evidence_view": "original", "original_image": True,
            "endpoint_text": endpoint_text, "requested_entity_id": entity_id or None,
            "candidate_base_object_record_ids": [base_id], "base_object_record_id": base_id,
            "base_object_record_ids": [base_id], "base_object_entity_id": entity_id or None,
            "candidate_entity_ids": [entity_id] if entity_id else [],
            "base_object_assertions": [base_claim.to_dict()],
            "candidate_detection_ids": [detection.detection_id],
            "candidate_region_ids": [detection.region_id], "detection_ids": [detection.detection_id],
            "linked_detection_records": [{**detection_row, "evidence_view": "original", "original_image": True}],
            "evidence_region_id": detection.region_id,
            "association_method": "test_unique_base_assertion_and_region", "reason": "unique test association"}


def _aggregate_dependency(endpoint_text, *, entity_id=None):
    base_claim = Claim("base-count", endpoint_text, K_OBJECT, endpoint_text, endpoint_text,
                       candidate="original", entity_id=entity_id or "")
    base_id = base_claim.record_id
    return {"dependency_schema_version": 2, "endpoint_identity_schema_version": 1,
            "endpoint_role": "subject", "status": "linked_aggregate",
            "evidence_view": "original", "original_image": True,
            "endpoint_text": endpoint_text, "requested_entity_id": entity_id or None,
            "base_object_entity_id": entity_id or None, "base_object_record_id": base_id,
            "base_object_record_ids": [base_id], "candidate_base_object_record_ids": [base_id],
            "candidate_entity_ids": [entity_id] if entity_id else [],
            "base_object_assertions": [base_claim.to_dict()], "candidate_detection_ids": [],
            "candidate_region_ids": [], "linked_detection_records": [],
            "association_method": "unique_base_assertion_aggregate_count",
            "reason": "synthetic image-wide aggregate association"}


def _rehash(row):
    operation = row["inspection_operation"]
    operation["operation_id"] = target_operation_sha256(operation)
    operation["evidence_provenance_id"] = f"target:{operation['operation_id'][:24]}"
    row["run_uuid"] = operation["run_uuid"]
    row["subject_dependency"] = operation.get("subject_dependency")
    row["object_dependency"] = operation.get("object_dependency")
    row["dependency_schema_version"] = 2
    result = row["final_inspection_result"]
    result["subject_dependency"] = operation.get("subject_dependency")
    result["object_dependency"] = operation.get("object_dependency")
    result["dependency_schema_version"] = 2
    if operation.get("operation_schema_version") == 3:
        identity = {field: operation[field] for field in (
            "image_sha256", "original_image_identity_schema", "original_image_identity_sha256",
            "image_width", "image_height", "image_color_representation", "original_image_context_id")}
        row.update(identity)
        row["original_image_identity"] = identity
        result["original_image_identity"] = identity
    if result.get("evidence"):
        result["evidence"][0]["provenance_id"] = operation["evidence_provenance_id"]
        if operation.get("operation_schema_version") == 3:
            result["evidence"][0]["original_image_identity"] = identity
    return row


def _bind_context_identity(row, context):
    operation = row["inspection_operation"]
    identity = context.target_identity_snapshot()
    operation["operation_schema_version"] = 3
    operation.update(identity)
    row["original_image_identity"] = identity
    result = row["final_inspection_result"]
    result["original_image_identity"] = identity
    for evidence in result.get("evidence", []):
        evidence["original_image_identity"] = identity
    return row


def _mutate_context_identity(context, *, width=None, height=None, color=None, identity_sha=None,
                             context_id=None):
    width = context.image_width if width is None else width
    height = context.image_height if height is None else height
    color = context.image_color_representation if color is None else color
    if identity_sha is None:
        identity_sha = original_image_identity_sha256_from_parts(
            context.image_rgb_sha256, width, height, color, context.original_image_identity_schema)
    detections = [{"label": row.label, "normalized_label": row.normalized_label,
                   "detection_id": row.detection_id, "region_id": row.region_id,
                   "box": list(row.box), "entity_id": row.entity_id,
                   "source": row.source, "simulated": row.simulated}
                  for row in context.detections]
    if context_id is None:
        context_id = original_image_context_sha256(
            image_rgb_sha256=context.image_rgb_sha256, identity_sha256=identity_sha,
            identity_schema=context.original_image_identity_schema, width=width, height=height,
            color_representation=color, view_id=context.view_id, detections=detections)
    return replace(context, image_width=width, image_height=height,
                   image_color_representation=color,
                   original_image_identity_sha256=identity_sha, context_id=context_id)


_UNSET = object()


def _set_claim(row, *, kind=None, object=_UNSET):
    claim = Claim.from_dict(row["final_inspection_result"]["claim"])
    if kind is not None:
        claim.kind = kind
    if object is not _UNSET:
        claim.object = object
    claim_dict = claim.to_dict()
    row["final_inspection_result"]["claim"] = claim_dict
    row["claim"] = claim.text
    row["claim_id"] = claim.record_id
    row["assertion_key"] = claim.assertion_key
    row["inspection_operation"]["claim_id"] = claim.id
    row["inspection_operation"]["assertion_key"] = claim.assertion_key
    return row


def _semantic_row(kind, subject, value, object="", *, entity_id="", object_entity_id=""):
    if kind == K_RELATION:
        text = f"The {subject} is {value} the {object}."
    elif kind == K_ACTION and object:
        text = f"The {subject} is {value} a {object}."
    elif kind == K_ACTION:
        text = f"The {subject} is {value}ing."
    elif kind == K_COUNT:
        text = f"There are {value} {subject}s."
    else:
        text = f"A {subject} is visible."
    row = _row("supported")
    claim = Claim("phase17-claim", text, kind, subject, value, object=object,
                  candidate="original", entity_id=entity_id, object_entity_id=object_entity_id)
    row["claim"] = claim.text
    row["claim_id"] = claim.record_id
    row["assertion_key"] = claim.assertion_key
    row["final_inspection_result"]["claim"] = claim.to_dict()
    operation = row["inspection_operation"]
    operation["claim_id"] = claim.id
    operation["assertion_key"] = claim.assertion_key
    operation["prompt_sha256"] = hashlib.sha256(
        TARGET_INSPECTION_PROMPT.format(selected_claim=claim.text).encode("utf-8")).hexdigest()
    if kind == K_COUNT:
        operation["subject_dependency"] = _aggregate_dependency(subject)
    elif kind in {"attribute", "action", "relation"}:
        operation["subject_dependency"] = _linked_dependency(
            "subject", endpoint_text=subject, entity_id=entity_id)
    if kind == K_RELATION or (kind == K_ACTION and object):
        operation["object_dependency"] = _linked_dependency(
            "object", endpoint_text=object, region_suffix="b", entity_id=object_entity_id)
    image = Image.new("RGB", (100, 100), "white")
    detections = []
    if kind == K_COUNT:
        detections = []
    elif kind in {"attribute", "action", "relation"}:
        detections.append(Detection(subject, BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test", entity_id=entity_id))
        if kind == K_RELATION or (kind == K_ACTION and object):
            detections.append(Detection(object, BBox(20.0, 0.0, 30.0, 10.0), source="synthetic-test",
                                         entity_id=object_entity_id))
    context = OriginalImageEvidenceContext.from_image(image, detections)
    _TEST_ORIGINAL_CONTEXTS[id(row)] = context
    _bind_context_identity(row, context)
    return _rehash(row)


def _assert_admitted(row):
    result = build_model_assisted_expanded_output("Raw caption.", [row])
    assert len(result["claims"]) == 1
    admitted = result["claims"][0]
    operation = row["inspection_operation"]
    assert operation["operation_id"] == target_operation_sha256(operation)
    assert operation["evidence_provenance_id"] == "target:" + operation["operation_id"][:24]
    assert admitted["subject_dependency"] == operation["subject_dependency"]
    assert admitted["object_dependency"] == operation["object_dependency"]
    assert admitted["independent"] is False and admitted["verified"] is False
    assert admitted["evidence"][0]["view"] == "original"
    return result


def _assert_rejected(row, reason):
    result = build_model_assisted_expanded_output("Raw caption.", [row])
    assert result["claims"] == []
    assert len(result["unresolved"]) == 1
    assert reason in result["unresolved"][0]["admission_problems"]
    operation = row["inspection_operation"]
    assert operation["operation_id"] == target_operation_sha256(operation)
    assert operation["evidence_provenance_id"] == "target:" + operation["operation_id"][:24]
    assert result["unresolved"][0]["independent"] is False
    assert result["unresolved"][0]["verified"] is False
    return result


def _row(verdict="supported", *, independent=False):
    text = "there is a supported sign"
    claim = Claim("c1", text, K_OBJECT, "sign", "sign", candidate="original")
    assertion_key = claim.assertion_key
    claim_id = claim.record_id
    family = "qwen"
    context_detections = [
        Detection(label, BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test")
        for label in ("sign", "person", "vehicle", "dog", "headlight")
    ] + [
        Detection(label, BBox(20.0, 0.0, 30.0, 10.0), source="synthetic-test")
        for label in ("car", "cup")
    ]
    context = _make_test_context(context_detections)
    operation = {
        "operation_schema_version": 3,
        "namespace": "target_specific", "condition_id": "E",
        "operation_type": "original_image_target_inspection",
        "run_uuid": str(uuid.uuid5(uuid.NAMESPACE_DNS, f"tavci-test-{verdict}")),
        "operation_id": "", "evidence_provenance_id": "",
        "claim_id": "c1", "assertion_key": assertion_key,
        "subject_dependency": None, "object_dependency": None,
        "policy_version": "original-claim-inspection-v1",
        "prompt_sha256": hashlib.sha256(TARGET_INSPECTION_PROMPT.format(selected_claim=text).encode("utf-8")).hexdigest(),
        "image_sha256": context.image_rgb_sha256, "evidence_view": "original", "independent": False,
        "provider": "llama.cpp-local", "model_id": "tavci-qwen2.5-vl-3b", "model_family": family,
        "status": "completed", "inspection_completed": True,
        "target_specific_request_invoked": True, "target_specific_request_sent": True,
        "successful_target_specific_calls": 1, "cache_hit": False,
        "reused_background_evidence": False, "machine_verdict": verdict,
        "visible_evidence": "A rectangular sign with black lettering is visible.", "limitations": "Text is small.",
        "response_sha256": "e" * 64, "simulated": False,
    }
    identity = context.target_identity_snapshot()
    operation.update(identity)
    operation["operation_id"] = target_operation_sha256(operation)
    operation["evidence_provenance_id"] = f"target:{operation['operation_id'][:24]}"
    result_status = {"supported": "supported", "contradicted": "unsupported"}.get(verdict, "uncertain")
    result = {"status": result_status,
              "verified": False, "dependency_schema_version": 2,
              "subject_dependency": None, "object_dependency": None,
              "original_image_identity": identity,
              "claim": claim.to_dict(),
              "evidence": [{"family": "vlm:qwen", "kind": "targeted_original_image_inspection",
                            "model_id": operation["model_id"], "view": "original",
                            "independent": independent,
                            "direction": {"supported": 1, "contradicted": -1}.get(verdict, 0),
                            "simulated": False, "provenance_id": operation["evidence_provenance_id"],
                            "original_image_identity": identity,
                            "detail": f"machine verdict={verdict}; visible evidence: A rectangular sign with black lettering is visible.; limitations: Text is small."}]}
    row = {
        "claim": text, "claim_id": claim_id, "source_view_ids": ["gamma"],
        "assertion_key": assertion_key, "machine_verdict": verdict,
        "condition_id": "E", "image_sha256": operation["image_sha256"],
        **identity, "original_image_identity": identity,
        "inspection_status": "completed", "inspection_operation": operation,
        "run_uuid": operation["run_uuid"], "dependency_schema_version": 2,
        "subject_dependency": None, "object_dependency": None,
        "final_inspection_result": result,
    }
    _TEST_ORIGINAL_CONTEXTS[id(row)] = context
    return row


def test_expanded_output_admits_only_provenanced_same_family_positive_and_preserves_raw_caption():
    raw = "The raw caption is preserved, word for word."
    rows = [_row("supported"), _row("contradicted"), _row("uncertain"), _row("not_assessable")]
    result = build_model_assisted_expanded_output(raw, rows)
    assert raw in result["text"]
    assert len(result["claims"]) == 1
    admitted = result["claims"][0]
    assert admitted["claim"] == "there is a supported sign"
    assert admitted["independent"] is False and admitted["verified"] is False
    assert admitted["evidence_id"] == "target:" + admitted["operation_id"][:24]
    assert admitted["image_sha256"] == rows[0]["image_sha256"]
    assert admitted["evidence"][0]["view"] == "original"
    assert result["used_for_primary_metrics"] is False
    assert "machine verdict: contradicted" in result["text"] and "excluded from asserted text" in result["text"]
    assert {x["machine_verdict"] for x in result["unresolved"]} == {"uncertain", "not_assessable"}


@pytest.mark.parametrize("path,value", [
    (("operation_id",), None),
    (("evidence_provenance_id",), None),
    (("prompt_sha256",), None),
    (("policy_version",), None),
    (("image_sha256",), None),
    (("run_uuid",), None),
    (("run_uuid",), "not-a-uuid"),
    (("claim_id",), None),
    (("assertion_key",), "f" * 64),
    (("provider",), "remote"),
    (("model_id",), "other-vlm"),
    (("model_family",), "other"),
    (("evidence_view",), "gamma"),
    (("independent",), True),
    (("inspection_completed",), False),
    (("target_specific_request_sent",), False),
    (("cache_hit",), True),
    (("successful_target_specific_calls",), 0),
    (("response_sha256",), "bad"),
    (("visible_evidence",), None),
    (("visible_evidence",), "   "),
    (("limitations",), None),
    (("target_specific_request_invoked",), False),
    (("reused_background_evidence",), True),
    (("simulated",), True),
    (("operation_type",), "generic_probe"),
])
def test_missing_or_inconsistent_required_provenance_fails_closed(path, value):
    row = _row()
    operation = row["inspection_operation"]
    if value is None:
        operation.pop(path[0])
    else:
        operation[path[0]] = value
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == []
    assert len(result["unresolved"]) == 1
    assert result["unresolved"][0]["verified"] is False


def test_row_claim_and_result_evidence_provenance_must_match_operation():
    row = _row()
    row["claim_id"] = "different-record"
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["evidence"][0]["view"] = "gamma"
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["evidence"] = []
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["evidence"][0]["independent"] = True
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["image_sha256"] = "f" * 64
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["evidence"][0]["kind"] = "generic_probe"
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["verified"] = True
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["final_inspection_result"]["evidence"][0]["detail"] = "machine verdict=supported; visible evidence: a different detail; limitations: text is small."
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row = _row()
    row["inspection_operation"]["condition_id"] = "F"
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]


def test_model_assisted_admission_rejects_evidence_that_only_repeats_claim():
    row = _row()
    operation = row["inspection_operation"]
    operation["visible_evidence"] = row["claim"]
    row["final_inspection_result"]["evidence"][0]["detail"] = (
        f"machine verdict=supported; visible evidence: {row['claim']}; limitations: Text is small.")
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == []
    assert "visible evidence merely repeats the claim" in result["unresolved"][0]["admission_problems"]


def test_model_assisted_admission_fails_closed_without_evidence_array():
    row = _row()
    row["final_inspection_result"] = {}
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == []
    assert len(result["unresolved"]) == 1
    assert any("missing original-view evidence" in problem
               for problem in result["unresolved"][0]["admission_problems"])


@pytest.mark.parametrize("where,mutation", [
    ("operation", lambda row: row["inspection_operation"].update(simulated=True)),
    ("evidence", lambda row: row["final_inspection_result"]["evidence"][0].update(simulated=True)),
    ("supported_negative", lambda row: row["final_inspection_result"]["evidence"][0].update(direction=-1)),
    ("supported_zero", lambda row: row["final_inspection_result"]["evidence"][0].update(direction=0)),
    ("contradicted_positive", lambda row: row["final_inspection_result"]["evidence"][0].update(direction=1)),
])
def test_model_assisted_output_rejects_simulated_or_direction_conflicted_rows(where, mutation):
    verdict = "contradicted" if where == "contradicted_positive" else "supported"
    row = _row(verdict)
    mutation(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == []
    assert len(result["unresolved"]) == 1
    assert result["unresolved"][0]["verified"] is False


def test_expanded_output_refuses_unresolved_dependent_claim_even_with_positive_qwen_response():
    row = _row("supported")
    _set_claim(row, kind="attribute")
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == []
    assert "dependent claim has no unique linked original-image region" in result["unresolved"][0]["admission_problems"]


def test_expanded_output_requires_dependency_and_region_provenance_to_match_every_layer():
    row = _row("supported")
    dependency = _linked_dependency("subject", endpoint_text="sign")
    operation = row["inspection_operation"]
    operation["subject_dependency"] = dependency
    row["subject_dependency"] = dependency
    _set_claim(row, kind="attribute")
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1

    row["condition_id"] = "F"
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]

    row["condition_id"] = "E"
    row["final_inspection_result"]["evidence"][0]["provenance_id"] = "target:" + "0" * 24
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]


def test_expanded_output_allows_only_linked_image_aggregate_for_count_claims():
    row = _row("supported")
    dependency = _aggregate_dependency("sign")
    operation = row["inspection_operation"]
    operation["subject_dependency"] = dependency
    row["subject_dependency"] = dependency
    _set_claim(row, kind="count")
    row["final_inspection_result"]["subject_dependency"] = dependency
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1

    missing_link = _row("supported")
    _set_claim(missing_link, kind="count")
    result = build_model_assisted_expanded_output("Raw.", [missing_link])
    assert result["claims"] == [] and result["unresolved"]


def test_phase16_c1_explicit_none_dependency_is_hashed_and_valid_object_operation_is_admitted():
    row = _row("supported")
    assert row["inspection_operation"]["subject_dependency"] is None
    assert row["inspection_operation"]["object_dependency"] is None
    assert row["inspection_operation"]["operation_id"] == target_operation_sha256(row["inspection_operation"])
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1


def test_phase16_c2_forged_64_hex_operation_id_fails_even_when_evidence_id_matches():
    row = _row("supported")
    operation = row["inspection_operation"]
    operation["operation_id"] = "f" * 64
    operation["evidence_provenance_id"] = "target:" + "f" * 24
    row["final_inspection_result"]["evidence"][0]["provenance_id"] = operation["evidence_provenance_id"]
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]
    assert any("operation_id does not match" in p for p in result["unresolved"][0]["admission_problems"])


def test_phase16_c3_missing_hash_required_field_fails():
    row = _row("supported")
    del row["inspection_operation"]["object_dependency"]
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and any(
        "missing operation field: object_dependency" in p for p in result["unresolved"][0]["admission_problems"])


@pytest.mark.parametrize("bad_id", ["a" * 63, "a" * 65, "g" * 64, "", None, 123])
def test_phase16_c4_operation_id_must_be_exact_sha256_hex(bad_id):
    row = _row("supported")
    row["inspection_operation"]["operation_id"] = bad_id
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]
    assert any("operation_id must be exactly 64 hexadecimal" in p
               for p in result["unresolved"][0]["admission_problems"])


@pytest.mark.parametrize("kind", ["object", "scene", "text"])
def test_phase16_c5_non_dependent_claims_hash_legitimate_none_dependencies(kind):
    row = _row("supported")
    _set_claim(row, kind=kind)
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1
    assert result["claims"][0]["subject_dependency"] is None
    assert result["claims"][0]["object_dependency"] is None


def test_phase16_c6_relation_requires_and_accepts_both_linked_endpoint_dependencies():
    row = _row("supported")
    subject = _linked_dependency("subject", endpoint_text="sign", region_suffix="a")
    object_ = _linked_dependency("object", region_suffix="b")
    _set_claim(row, kind="relation", object="car")
    row["inspection_operation"]["subject_dependency"] = subject
    row["inspection_operation"]["object_dependency"] = object_
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1
    assert result["claims"][0]["subject_dependency"] == subject
    assert result["claims"][0]["object_dependency"] == object_


def test_phase16_c7_relation_with_unresolved_object_cannot_be_admitted():
    row = _row("supported")
    subject = _linked_dependency("subject", endpoint_text="sign")
    unresolved_object = {"dependency_schema_version": 2, "endpoint_role": "object",
                         "status": "ambiguous_head_match", "evidence_view": "original",
                         "original_image": True, "candidate_region_ids": ["r1", "r2"]}
    _set_claim(row, kind="relation", object="car")
    row["inspection_operation"]["subject_dependency"] = subject
    row["inspection_operation"]["object_dependency"] = unresolved_object
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]
    assert any("required object endpoint is unresolved" in p
               for p in result["unresolved"][0]["admission_problems"])


def test_phase16_b7_intransitive_action_is_admitted_with_only_its_linked_subject():
    row = _row("supported")
    _set_claim(row, kind="action", object="")
    row["inspection_operation"]["subject_dependency"] = _linked_dependency("subject", endpoint_text="sign")
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert len(result["claims"]) == 1
    assert result["claims"][0]["subject_dependency"]["status"] == "linked"
    assert result["claims"][0]["object_dependency"] is None


def test_phase16_b8_transitive_action_with_ambiguous_object_cannot_be_admitted():
    row = _row("supported")
    _set_claim(row, kind="action", object="cup")
    row["inspection_operation"]["subject_dependency"] = _linked_dependency("subject", endpoint_text="sign")
    row["inspection_operation"]["object_dependency"] = {
        "dependency_schema_version": 2, "endpoint_role": "object", "status": "ambiguous_head_match",
        "evidence_view": "original", "original_image": True,
        "candidate_region_ids": ["region:one", "region:two"]}
    _rehash(row)
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]
    assert any("required object endpoint is unresolved" in p
               for p in result["unresolved"][0]["admission_problems"])


def test_phase16_transitive_action_cannot_drop_object_argument_while_retaining_old_assertion_key():
    row = _row("supported")
    _set_claim(row, kind="action", object="cup")
    row["inspection_operation"]["subject_dependency"] = _linked_dependency("subject", endpoint_text="sign")
    row["inspection_operation"]["object_dependency"] = _linked_dependency("object", endpoint_text="cup", region_suffix="b")
    _rehash(row)
    del row["final_inspection_result"]["claim"]["object"]
    result = build_model_assisted_expanded_output("Raw.", [row])
    assert result["claims"] == [] and result["unresolved"]
    assert any("inspected claim cannot be reconstructed" in p
               for p in result["unresolved"][0]["admission_problems"])


def test_phase16_c8_cross_run_and_condition_reuse_fails():
    for field, value in (("run_uuid", str(uuid.uuid4())), ("condition_id", "F")):
        row = _row("supported")
        row["inspection_operation"][field] = value
        result = build_model_assisted_expanded_output("Raw.", [row])
        assert result["claims"] == [] and result["unresolved"]

def test_conservative_renderer_stays_separate_and_target_remains_unverified():
    claim = Claim("c1", "there is a red car", K_OBJECT, "car", "car")
    v = ClaimVerdict(claim, SUPPORTED, False, 0.0, 0.0,
                     [Evidence("vlm:qwen", "target", 1, 0.7, "machine assessment", "qwen",
                               independent=False, view="original")], "machine only")
    conservative = render(RenderInput([v]), "detailed")
    expanded = build_model_assisted_expanded_output("Raw caption.", [_row()])
    assert "Evidence-supported details:" not in conservative
    assert "same-family model-supported" in expanded["text"]


# Phase 17 claim-to-endpoint identity binding. Every adversarial case begins with
# a valid, fully hashed builder record; dependency mutations are re-hashed unless
# the specific test is checking cross-layer divergence.
def test_phase17_a_valid_relation_binds_both_claim_endpoints_and_original_regions():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    result = _assert_admitted(row)
    assert result["claims"][0]["subject_dependency"]["endpoint_text"] == "person"
    assert result["claims"][0]["object_dependency"]["endpoint_text"] == "car"


def test_phase17_valid_claim_verifier_dependencies_reach_builder_with_bound_snapshots():
    image = Image.new("RGB", (80, 40), "white")
    detections = [Detection("person", BBox(0, 0, 10, 10), 0.99, "synthetic-test", entity_id="person-1"),
                  Detection("car", BBox(30, 0, 40, 10), 0.99, "synthetic-test", entity_id="car-1")]
    base_person = Claim("person-base", "there is a person", K_OBJECT, "person", "person",
                        candidate="original", entity_id="person-1")
    base_car = Claim("car-base", "there is a car", K_OBJECT, "car", "car",
                     candidate="original", entity_id="car-1")
    relation = Claim("relation", "The person is next to the car.", K_RELATION,
                     "person", "next to", "car", candidate="original",
                     entity_id="person-1", object_entity_id="car-1")
    verifier = ClaimVerifier(Toolbox(generator=ScriptedVLM(), usage=UsageTracker()))
    verdicts = verifier.verify([base_person, base_car, relation],
                               InspectionContext(image, detections, grounder_ran=True))
    relation_verdict = next(v for v in verdicts if v.claim.id == "relation")
    assert relation_verdict.subject_dependency["endpoint_identity_schema_version"] == 1
    assert relation_verdict.object_dependency["endpoint_identity_schema_version"] == 1
    row = _semantic_row(K_RELATION, "person", "next to", "car",
                        entity_id="person-1", object_entity_id="car-1")
    actual_context = OriginalImageEvidenceContext.from_image(image, detections)
    _TEST_ORIGINAL_CONTEXTS[id(row)] = actual_context
    _bind_context_identity(row, actual_context)
    row["inspection_operation"]["subject_dependency"] = relation_verdict.subject_dependency
    row["inspection_operation"]["object_dependency"] = relation_verdict.object_dependency
    _rehash(row)
    result = _assert_admitted(row)
    assert result["claims"][0]["subject_dependency"]["base_object_assertions"][0]["record_id"] == base_person.record_id
    assert result["claims"][0]["object_dependency"]["base_object_assertions"][0]["record_id"] == base_car.record_id


def test_phase17_b_object_endpoint_text_mismatch_is_rejected_after_valid_rehash():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    row["inspection_operation"]["object_dependency"]["endpoint_text"] = "dog"
    _rehash(row)
    _assert_rejected(row, "object endpoint text does not match reconstructed claim object")


def test_phase17_c_subject_endpoint_text_mismatch_is_rejected_after_valid_rehash():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    row["inspection_operation"]["subject_dependency"]["endpoint_text"] = "vehicle"
    _rehash(row)
    _assert_rejected(row, "subject endpoint text does not match reconstructed claim subject")


def test_phase17_d_explicit_object_entity_id_mismatch_is_rejected_after_valid_rehash():
    row = _semantic_row(K_RELATION, "person", "next to", "car", object_entity_id="car-2")
    row["inspection_operation"]["object_dependency"] = _linked_dependency(
        "object", endpoint_text="car", region_suffix="b", entity_id="car-1")
    _rehash(row)
    _assert_rejected(row, "object dependency entity identity does not match reconstructed claim")


def test_phase17_e_explicit_subject_entity_id_mismatch_is_rejected_after_valid_rehash():
    row = _semantic_row(K_RELATION, "person", "next to", "car", entity_id="person-2")
    row["inspection_operation"]["subject_dependency"] = _linked_dependency(
        "subject", endpoint_text="person", entity_id="person-1")
    _rehash(row)
    _assert_rejected(row, "subject dependency entity identity does not match reconstructed claim")


def test_phase17_f_matching_endpoint_text_cannot_hide_wrong_base_object_assertion():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    bad = _linked_dependency("object", endpoint_text="dog", region_suffix="b", detection_label="dog")
    bad["endpoint_text"] = "car"
    row["inspection_operation"]["object_dependency"] = bad
    _rehash(row)
    _assert_rejected(row, "object linked base-object assertion is incompatible with reconstructed claim endpoint")


@pytest.mark.parametrize("mutation,reason", [
    ("row", "object dependency differs across row, operation and result"),
    ("operation_result", "object dependency differs across row, operation and result"),
])
def test_phase17_g_cross_layer_dependency_mutations_are_rejected(mutation, reason):
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    original = copy.deepcopy(row["object_dependency"])
    if mutation == "row":
        row["object_dependency"] = {**original, "endpoint_text": "dog"}
    else:
        row["inspection_operation"]["object_dependency"]["endpoint_text"] = "dog"
        _rehash(row)
        row["object_dependency"] = original
    _assert_rejected(row, reason)


def test_phase17_h_ambiguous_endpoint_is_not_admitted():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    dep = row["inspection_operation"]["object_dependency"]
    dep["status"] = "ambiguous_region"
    dep["candidate_region_ids"] = [dep["evidence_region_id"], "region:second-candidate"]
    _rehash(row)
    _assert_rejected(row, "required object endpoint is unresolved or lacks original-region provenance")


def test_phase17_i_valid_intransitive_action_needs_no_fabricated_object_endpoint():
    row = _semantic_row(K_ACTION, "person", "run", "")
    result = _assert_admitted(row)
    assert result["claims"][0]["subject_dependency"]["status"] == "linked"
    assert result["claims"][0]["object_dependency"] is None


def test_phase17_j_transitive_action_object_mismatch_is_rejected_after_valid_rehash():
    row = _semantic_row(K_ACTION, "person", "hold", "cup")
    row["inspection_operation"]["object_dependency"] = _linked_dependency(
        "object", endpoint_text="bottle", region_suffix="b")
    _rehash(row)
    _assert_rejected(row, "object endpoint text does not match reconstructed claim object")


def test_phase17_k_count_aggregate_is_bound_to_claim_category():
    row = _semantic_row(K_COUNT, "car", "3")
    row["inspection_operation"]["subject_dependency"] = _aggregate_dependency("dog")
    _rehash(row)
    _assert_rejected(row, "subject endpoint text does not match reconstructed claim subject")


def test_phase17_l_endpoint_case_punctuation_and_whitespace_normalize_deterministically():
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    row["inspection_operation"]["subject_dependency"]["endpoint_text"] = "  PERSON!!!  "
    _rehash(row)
    _assert_admitted(row)


def test_phase17_l2_endpoint_plural_lemma_is_normalized_without_dropping_tokens():
    row = _semantic_row(K_RELATION, "cars", "next to", "truck")
    row["inspection_operation"]["subject_dependency"]["endpoint_text"] = "car"
    _rehash(row)
    _assert_admitted(row)


def test_phase17_m_compound_endpoint_is_not_collapsed_to_its_head_noun():
    row = _semantic_row(K_RELATION, "sports car", "next to", "person")
    row["inspection_operation"]["subject_dependency"]["endpoint_text"] = "car"
    _rehash(row)
    _assert_rejected(row, "subject endpoint text does not match reconstructed claim subject")


@pytest.mark.parametrize("mutation,reason", [
    ("subject_missing", "subject endpoint is unresolved or lacks original-region provenance"),
    ("object_missing", "required object endpoint is unresolved or lacks original-region provenance"),
    ("empty_endpoint", "required object endpoint is unresolved or lacks original-region provenance"),
    ("missing_base_snapshot", "object dependency lacks a canonical linked base-object assertion"),
])
def test_phase17_n_missing_or_malformed_required_endpoint_fails_closed(mutation, reason):
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    operation = row["inspection_operation"]
    if mutation == "subject_missing":
        operation["subject_dependency"] = None
    elif mutation == "object_missing":
        operation["object_dependency"] = None
    elif mutation == "empty_endpoint":
        operation["object_dependency"]["endpoint_text"] = "  "
    else:
        operation["object_dependency"]["base_object_assertions"] = []
    _rehash(row)
    _assert_rejected(row, reason)


def test_phase17_o_recomputed_hash_cannot_bind_wrong_explicit_object_entity():
    row = _semantic_row(K_RELATION, "person", "next to", "car", object_entity_id="car-1")
    claim = Claim.from_dict(row["final_inspection_result"]["claim"])
    claim.object_entity_id = "car-2"
    row["final_inspection_result"]["claim"] = claim.to_dict()
    row["claim_id"] = claim.record_id
    row["assertion_key"] = claim.assertion_key
    row["claim"] = claim.text
    row["inspection_operation"]["claim_id"] = claim.id
    row["inspection_operation"]["assertion_key"] = claim.assertion_key
    row["inspection_operation"]["prompt_sha256"] = hashlib.sha256(
        TARGET_INSPECTION_PROMPT.format(selected_claim=claim.text).encode("utf-8")).hexdigest()
    _rehash(row)
    _assert_rejected(row, "object dependency entity identity does not match reconstructed claim")


def test_phase17_linked_detection_entity_must_match_explicit_endpoint():
    row = _semantic_row(K_RELATION, "person", "next to", "car", object_entity_id="car-2")
    row["inspection_operation"]["object_dependency"]["linked_detection_records"][0]["entity_id"] = "car-1"
    _rehash(row)
    _assert_rejected(row, "object linked detection entity identity conflicts with claim/base assertion")


@pytest.mark.parametrize("mutation,reason", [
    ("mixed_base_ids", "object base-object record IDs do not match canonical assertion snapshots"),
    ("nonfinite_detection_box", "non_finite_coordinate"),
    ("malformed_candidate_entities", "object candidate entity IDs do not match assertion snapshots"),
    ("malformed_claim_kind", "inspected claim cannot be reconstructed from its serialized schema"),
])
def test_phase17_malformed_nested_records_fail_closed_without_raising(mutation, reason):
    row = _semantic_row(K_RELATION, "person", "next to", "car")
    if mutation == "mixed_base_ids":
        row["inspection_operation"]["object_dependency"]["base_object_record_ids"] = ["valid-id", []]
        _rehash(row)
    elif mutation == "nonfinite_detection_box":
        row["inspection_operation"]["object_dependency"]["linked_detection_records"][0]["box"] = [float("nan"), 0, 10, 10]
        _rehash(row)
    elif mutation == "malformed_candidate_entities":
        row["inspection_operation"]["object_dependency"]["candidate_entity_ids"] = [[]]
        _rehash(row)
    else:
        row["final_inspection_result"]["claim"]["kind"] = []
    _assert_rejected(row, reason)


def _rewrite_linked_snapshot(row, role="subject", *, box=None, label=None, entity_id=_UNSET):
    dependency = row["inspection_operation"][f"{role}_dependency"]
    raw = dependency["linked_detection_records"][0]
    label = raw["label"] if label is None else label
    entity_id = raw.get("entity_id", "") if entity_id is _UNSET else entity_id
    if box is None:
        box = raw["box"]
    if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(x) in (int, float) for x in box):
        detection = Detection(label, BBox(*box), source=raw["source"], entity_id=entity_id)
        snapshot = {**detection.to_dict(), "evidence_view": "original", "original_image": True}
        dependency["linked_detection_records"] = [snapshot]
        dependency["detection_ids"] = [detection.detection_id]
        dependency["candidate_detection_ids"] = [detection.detection_id]
        dependency["candidate_region_ids"] = [detection.region_id]
        dependency["evidence_region_id"] = detection.region_id
    else:
        raw["box"] = box
    _rehash(row)
    return row


def _phase18_reject(row, reason, context=None):
    if context is None:
        context = _TEST_ORIGINAL_CONTEXTS.get(id(row))
    result = _build_model_assisted_expanded_output(
        "Raw caption.", [row], original_image_context=context)
    assert result["claims"] == []
    assert len(result["unresolved"]) == 1
    unresolved = result["unresolved"][0]
    assert unresolved["machine_verdict"] == "supported"
    assert unresolved["independent"] is False and unresolved["verified"] is False
    assert unresolved["evidence"]  # retained as machine provenance, never admitted as independent evidence
    assert reason in unresolved["admission_problems"]
    assert unresolved["subject_dependency"] == row["inspection_operation"].get("subject_dependency")
    if row["inspection_operation"].get("object_dependency") is not None:
        assert unresolved["object_dependency"] == row["inspection_operation"]["object_dependency"]
    return unresolved


@pytest.mark.parametrize("box,reason", [
    ((15, 5, 15, 5), "non_positive_width"),
    ((20, 5, 10, 15), "non_positive_width"),
    ((10, 20, 20, 10), "non_positive_height"),
    ((-10, 5, 20, 30), "negative_coordinate"),
    ((10, 5, 101, 30), "exceeds_image_width"),
    ((10, 5, 30, 101), "exceeds_image_height"),
    ((100000, 100000, 100010, 100010), "exceeds_image_width"),
    ((float("nan"), 0, 10, 10), "non_finite_coordinate"),
    ((0, float("inf"), 10, 10), "non_finite_coordinate"),
    ((0, 0, 10, float("-inf")), "non_finite_coordinate"),
    (("0", 0, 10, 10), "invalid_coordinate_type"),
    ((False, 0, 10, 10), "invalid_coordinate_type"),
    ((None, 0, 10, 10), "invalid_coordinate_type"),
    ((0, 0, 10), "invalid_coordinate_count"),
])
def test_phase18_geometry_attacks_fail_at_expanded_output_boundary(box, reason):
    row = _semantic_row("attribute", "sign", "red")
    _rewrite_linked_snapshot(row, box=list(box))
    unresolved = _phase18_reject(row, reason)
    assert unresolved["subject_dependency"]["status"] == "linked"
    assert "visible evidence" in unresolved["evidence"][0]["detail"]


def test_phase18_valid_right_bottom_boundary_box_is_admitted_when_context_contains_it():
    row = _semantic_row("attribute", "sign", "red")
    _rewrite_linked_snapshot(row, box=[0.0, 0.0, 100.0, 100.0])
    context = OriginalImageEvidenceContext.from_image(
        Image.new("RGB", (100, 100), "white"),
        [Detection("sign", BBox(0.0, 0.0, 100.0, 100.0), source="synthetic-test")])
    _bind_context_identity(row, context)
    _rehash(row)
    result = _build_model_assisted_expanded_output(
        "Raw.", [row], original_image_context=context)
    assert len(result["claims"]) == 1
    assert bbox_geometry_error([0.0, 0.0, 100.0, 100.0], 100, 100) is None


def test_phase18_fabricated_valid_detection_fails_even_after_all_ids_and_hashes_are_recomputed():
    row = _semantic_row("attribute", "sign", "red")
    _rewrite_linked_snapshot(row, box=[40.0, 40.0, 50.0, 50.0])
    unresolved = _phase18_reject(row, "detection_not_in_original_context")
    assert "region_identity_mismatch" in unresolved["admission_problems"] or "detection_not_in_original_context" in unresolved["admission_problems"]


def test_phase18_other_image_and_stale_context_hashes_are_rejected():
    row = _semantic_row("attribute", "sign", "red")
    stale = OriginalImageEvidenceContext.from_image(
        Image.new("RGB", (100, 100), "black"),
        [Detection("sign", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test")])
    _phase18_reject(row, "image_hash_mismatch", stale)


def test_phase18_transformed_context_is_rejected():
    row = _semantic_row("attribute", "sign", "red")
    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    transformed = replace(context, view_id="gamma")
    unresolved = _phase18_reject(row, "transformed_view_context_rejected", transformed)
    assert "original_image_context_identity_mismatch" in unresolved["admission_problems"]


@pytest.mark.parametrize("mutation,reason", [
    ("detection_id", "detection_not_in_original_context"),
    ("region_id", "region_identity_mismatch"),
    ("label", "detection_not_in_original_context"),
    ("entity_id", "entity_identity_mismatch"),
])
def test_phase18_snapshot_identity_and_label_changes_do_not_match_original_context(mutation, reason):
    row = _semantic_row("attribute", "sign", "red")
    dep = row["inspection_operation"]["subject_dependency"]
    record = dep["linked_detection_records"][0]
    if mutation == "detection_id":
        record["detection_id"] = "detection:" + "f" * 24
        dep["detection_ids"] = dep["candidate_detection_ids"] = [record["detection_id"]]
    elif mutation == "region_id":
        record["region_id"] = "region:" + "e" * 24
        dep["candidate_region_ids"] = dep["evidence_region_id"] = [record["region_id"]][0]
    elif mutation == "label":
        _rewrite_linked_snapshot(row, label="dog")
        return _phase18_reject(row, reason)
    else:
        record["entity_id"] = "forged-entity"
    _rehash(row)
    return _phase18_reject(row, reason)


def test_phase18_relation_requires_trusted_original_context_for_both_endpoints():
    valid = _semantic_row(K_RELATION, "person", "next to", "car")
    assert len(_build_model_assisted_expanded_output(
        "Raw.", [valid], original_image_context=_TEST_ORIGINAL_CONTEXTS[id(valid)])["claims"]) == 1

    fabricated_object = _semantic_row(K_RELATION, "person", "next to", "car")
    _rewrite_linked_snapshot(fabricated_object, "object", box=[70.0, 70.0, 80.0, 80.0])
    _phase18_reject(fabricated_object, "detection_not_in_original_context")

    invalid_object = _semantic_row(K_RELATION, "person", "next to", "car")
    _rewrite_linked_snapshot(invalid_object, "object", box=[20.0, 5.0, 10.0, 15.0])
    _phase18_reject(invalid_object, "non_positive_width")

    invalid_subject = _semantic_row(K_RELATION, "person", "next to", "car")
    _rewrite_linked_snapshot(invalid_subject, "subject", box=[-1.0, 0.0, 10.0, 10.0])
    _phase18_reject(invalid_subject, "negative_coordinate")


def test_phase18_multiple_same_head_regions_are_ambiguous_but_explicit_identity_selects_one():
    ambiguous = _semantic_row(K_RELATION, "person", "next to", "car")
    image = Image.new("RGB", (100, 100), "white")
    context = OriginalImageEvidenceContext.from_image(image, [
        Detection("person", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test"),
        Detection("car", BBox(20.0, 0.0, 30.0, 10.0), source="synthetic-test"),
        Detection("car", BBox(50.0, 0.0, 60.0, 10.0), source="synthetic-test"),
    ])
    _bind_context_identity(ambiguous, context)
    _rehash(ambiguous)
    _phase18_reject(ambiguous, "object endpoint has multiple original-image regions without a unique association", context)

    identified = _semantic_row(K_RELATION, "person", "next to", "car",
                              entity_id="person-1", object_entity_id="car-2")
    identified_context = OriginalImageEvidenceContext.from_image(image, [
        Detection("person", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test", entity_id="person-1"),
        Detection("car", BBox(20.0, 0.0, 30.0, 10.0), source="synthetic-test", entity_id="car-2"),
        Detection("car", BBox(50.0, 0.0, 60.0, 10.0), source="synthetic-test", entity_id="car-1"),
    ])
    _bind_context_identity(identified, identified_context)
    _rehash(identified)
    assert len(_build_model_assisted_expanded_output(
        "Raw.", [identified], original_image_context=identified_context)["claims"]) == 1


def test_phase18_exact_duplicate_queries_deduplicate_but_conflicting_identity_records_fail():
    image = Image.new("RGB", (100, 100), "white")
    detection = Detection("sign", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test")
    deduplicated = OriginalImageEvidenceContext.from_image(image, [detection, copy.deepcopy(detection)])
    assert len(deduplicated.detections) == 1
    row = _semantic_row("attribute", "sign", "red")
    assert len(_build_model_assisted_expanded_output("Raw.", [row], original_image_context=deduplicated)["claims"]) == 1

    conflicted = OriginalImageEvidenceContext.from_image(image, [
        Detection("sign", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test", entity_id="one"),
        Detection("sign", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test", entity_id="two"),
    ])
    _phase18_reject(row, "conflicting_duplicate_detection", conflicted)


@pytest.mark.parametrize("kind,subject,value,object", [
    ("action", "person", "run", ""),
    ("action", "person", "hold", "cup"),
])
def test_phase18_intransitive_action_remains_valid_and_transitive_needs_original_object(kind, subject, value, object):
    row = _semantic_row(kind, subject, value, object)
    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    if not object:
        result = _build_model_assisted_expanded_output("Raw.", [row], original_image_context=context)
        assert len(result["claims"]) == 1
        assert result["claims"][0]["object_dependency"] is None
    else:
        _rewrite_linked_snapshot(row, "object", box=[70.0, 70.0, 80.0, 80.0])
        _phase18_reject(row, "detection_not_in_original_context")


def test_phase18_aggregate_count_keeps_image_level_policy_and_rejects_wrong_category_or_image():
    row = _semantic_row(K_COUNT, "car", "3")
    assert len(_build_model_assisted_expanded_output(
        "Raw.", [row], original_image_context=_TEST_ORIGINAL_CONTEXTS[id(row)])["claims"]) == 1
    wrong_category = _semantic_row(K_COUNT, "car", "3")
    wrong_category["inspection_operation"]["subject_dependency"] = _aggregate_dependency("dog")
    _rehash(wrong_category)
    _phase18_reject(wrong_category, "subject endpoint text does not match reconstructed claim subject")
    other_image = OriginalImageEvidenceContext.from_image(Image.new("RGB", (100, 100), "black"), [])
    _phase18_reject(row, "image_hash_mismatch", other_image)

    fabricated_region = _semantic_row(K_COUNT, "car", "3")
    fabricated_region["inspection_operation"]["subject_dependency"]["evidence_region_id"] = "region:fake"
    _rehash(fabricated_region)
    _phase18_reject(fabricated_region, "count aggregate dependency unexpectedly claims a per-instance evidence region")


def test_phase18_missing_malformed_and_cross_layer_contexts_fail_closed():
    row = _semantic_row("attribute", "sign", "red")
    result = _build_model_assisted_expanded_output("Raw.", [row])
    assert not result["claims"] and "missing_original_image_context" in result["unresolved"][0]["admission_problems"]

    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    malformed = replace(context, image_width=0)
    _phase18_reject(row, "invalid_image_dimensions", malformed)

    malformed_list = replace(context, detections=("not-a-detection",))
    _phase18_reject(row, "malformed_original_detection_record", malformed_list)

    wrong_view_record = replace(context.detections[0], view_id="gamma")
    transformed_record_context = replace(context, detections=(wrong_view_record,))
    _phase18_reject(row, "malformed_original_detection_record", transformed_record_context)

    row = _semantic_row("attribute", "sign", "red")
    row["final_inspection_result"]["subject_dependency"] = None
    _rehash(row)
    row["final_inspection_result"]["subject_dependency"] = None
    _phase18_reject(row, "subject dependency differs across row, operation and result")


@pytest.mark.parametrize("layer", ["row", "result", "operation"])
def test_phase18_cross_layer_detection_snapshot_tampering_is_rejected(layer):
    row = _semantic_row("attribute", "sign", "red")
    row["subject_dependency"] = copy.deepcopy(row["inspection_operation"]["subject_dependency"])
    row["final_inspection_result"]["subject_dependency"] = copy.deepcopy(
        row["inspection_operation"]["subject_dependency"])
    if layer == "operation":
        row["inspection_operation"]["subject_dependency"]["linked_detection_records"][0]["label"] = "dog"
        operation = row["inspection_operation"]
        operation["operation_id"] = target_operation_sha256(operation)
        operation["evidence_provenance_id"] = f"target:{operation['operation_id'][:24]}"
        row["final_inspection_result"]["evidence"][0]["provenance_id"] = operation["evidence_provenance_id"]
    elif layer == "row":
        row["subject_dependency"]["linked_detection_records"][0]["label"] = "dog"
    else:
        row["final_inspection_result"]["subject_dependency"]["linked_detection_records"][0]["label"] = "dog"
    result = _build_model_assisted_expanded_output(
        "Raw.", [row], original_image_context=_TEST_ORIGINAL_CONTEXTS[id(row)])
    assert result["claims"] == []
    assert "subject dependency differs across row, operation and result" in result["unresolved"][0]["admission_problems"]


def test_phase18_verifier_omits_invalid_geometry_and_deduplicates_repeated_grounder_queries():
    image = Image.new("RGB", (100, 100), "white")
    base = Claim("base-sign", "there is a sign", K_OBJECT, "sign", "sign")
    attribute = Claim("red-sign", "the sign is red", "attribute", "sign", "red", property_name="color")
    invalid = Detection("sign", BBox(1, 1, 1, 8), source="synthetic-test")
    verifier = ClaimVerifier(Toolbox(generator=ScriptedVLM(), usage=UsageTracker()))
    verdict = next(v for v in verifier.verify([base, attribute], InspectionContext(image, [invalid]))
                   if v.claim.id == "red-sign")
    assert verdict.subject_dependency["status"] == "unresolved_no_region"
    assert verdict.evidence == []

    duplicate = Detection("sign", BBox(0, 0, 10, 10), source="synthetic-test")
    duplicate_verdict = next(v for v in verifier.verify(
        [base, attribute], InspectionContext(image, [duplicate, copy.deepcopy(duplicate)]))
        if v.claim.id == "red-sign")
    assert duplicate_verdict.subject_dependency["status"] == "linked"
    assert len(duplicate_verdict.subject_dependency["linked_detection_records"]) == 1


def test_phase19_exact_phase18_shape_substitution_attack_is_rejected_after_consistent_context_hashing():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    target_context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    target_image = Image.new("RGB", (100, 100), "white")
    substitute_image = Image.frombytes("RGB", (50, 200), target_image.tobytes())
    assert target_image.tobytes() == substitute_image.tobytes()
    substitute = OriginalImageEvidenceContext.from_image(substitute_image, [
        Detection("person", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test")])
    assert target_context.image_rgb_sha256 == substitute.image_rgb_sha256
    assert target_context.original_image_identity_sha256 != substitute.original_image_identity_sha256
    # The operation remains bound to the true 100x100 target. The substituted
    # context has valid detector IDs and a freshly computed complete fingerprint.
    _rehash(row)
    _phase18_reject(row, "original image context image_width does not match target operation", substitute)

    # Recompute every serialized identity-bearing layer and operation digest for
    # the 50x200 substitute, while the separately supplied trusted context remains
    # the actual 100x100 original. The builder still rejects the substituted op.
    forged_operation = copy.deepcopy(row)
    forged_operation["inspection_operation"].update(substitute.target_identity_snapshot())
    _rehash(forged_operation)
    _phase18_reject(forged_operation,
                    "original image context image_width does not match target operation",
                    target_context)


def test_phase19_recomputed_context_fingerprint_cannot_make_mutated_dimensions_match_operation():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    forged = _mutate_context_identity(context, width=50, height=200)
    assert forged.context_id != context.context_id
    assert forged.original_image_identity_sha256 != context.original_image_identity_sha256
    _phase18_reject(row, "original image context image_width does not match target operation", forged)


def test_phase19_context_identity_tampering_with_valid_same_size_other_pixels_is_rejected():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    other = OriginalImageEvidenceContext.from_image(Image.new("RGB", (100, 100), "black"), [
        Detection("person", BBox(0.0, 0.0, 10.0, 10.0), source="synthetic-test")])
    _phase18_reject(row, "image_hash_mismatch", other)


@pytest.mark.parametrize("field,value,reason", [
    ("image_width", 0, "invalid_image_dimensions"),
    ("image_width", -1, "invalid_image_dimensions"),
    ("image_width", "100", "invalid_image_dimensions"),
    ("image_height", None, "invalid_image_dimensions"),
    ("image_color_representation", "RGBA", "invalid_image_color_representation"),
    ("original_image_identity_schema", "tavci-original-image-identity-v0", "unsupported_original_image_identity_schema"),
    ("original_image_identity_sha256", "not-a-digest", "malformed_original_image_identity"),
])
def test_phase19_malformed_typed_context_identity_fields_fail_closed(field, value, reason):
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    malformed = replace(context, **{field: value})
    _phase18_reject(row, reason, malformed)


def test_phase19_operation_identity_tampering_is_rejected_after_operation_and_row_rehash():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    operation = row["inspection_operation"]
    operation["image_width"] += 1
    operation["original_image_identity_sha256"] = original_image_identity_sha256_from_parts(
        operation["image_sha256"], operation["image_width"], operation["image_height"],
        operation["image_color_representation"], operation["original_image_identity_schema"])
    _rehash(row)  # rehashes operation, row, result and evidence snapshots consistently
    _phase18_reject(row, "original image context image_width does not match target operation")


def test_phase19_row_identity_tampering_is_rejected_even_when_operation_hash_is_valid():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    row["image_width"] += 1
    row["original_image_identity"]["image_width"] += 1
    _phase18_reject(row, "row image_width does not match target operation")


@pytest.mark.parametrize("layer", ["result", "evidence"])
def test_phase19_result_and_target_evidence_identity_must_match_operation(layer):
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    if layer == "result":
        row["final_inspection_result"]["original_image_identity"]["image_height"] += 1
    else:
        row["final_inspection_result"]["evidence"][0]["original_image_identity"]["image_height"] += 1
    _phase18_reject(row, "result complete original-image identity does not match target operation"
                    if layer == "result" else "target evidence original-image identity does not match operation")


@pytest.mark.parametrize("mutation,reason", [
    ("identity_empty", "missing or invalid operation hash field: original_image_identity_sha256"),
    ("identity_short", "missing or invalid operation hash field: original_image_identity_sha256"),
    ("identity_long", "missing or invalid operation hash field: original_image_identity_sha256"),
    ("identity_nonhex", "missing or invalid operation hash field: original_image_identity_sha256"),
    ("identity_wrong_type", "missing or invalid operation hash field: original_image_identity_sha256"),
    ("width_zero", "invalid operation image dimension: image_width"),
    ("width_bool", "invalid operation image dimension: image_width"),
    ("color", "invalid image_color_representation"),
    ("schema", "unsupported original_image_identity_schema"),
])
def test_phase19_invalid_operation_identity_fields_fail_closed(mutation, reason):
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    operation = row["inspection_operation"]
    if mutation == "identity_empty":
        operation["original_image_identity_sha256"] = ""
    elif mutation == "identity_short":
        operation["original_image_identity_sha256"] = "a" * 63
    elif mutation == "identity_long":
        operation["original_image_identity_sha256"] = "a" * 65
    elif mutation == "identity_nonhex":
        operation["original_image_identity_sha256"] = "g" * 64
    elif mutation == "identity_wrong_type":
        operation["original_image_identity_sha256"] = 17
    elif mutation == "width_zero":
        operation["image_width"] = 0
    elif mutation == "width_bool":
        operation["image_width"] = True
    elif mutation == "color":
        operation["image_color_representation"] = "RGBA"
    elif mutation == "schema":
        operation["original_image_identity_schema"] = "tavci-original-image-identity-v0"
    _rehash(row)
    _phase18_reject(row, reason)


@pytest.mark.parametrize("field,reason", [
    ("original_image_identity_sha256", "missing operation field: original_image_identity_sha256"),
    ("image_height", "missing operation field: image_height"),
])
def test_phase19_missing_required_identity_operation_field_stays_unresolved(field, reason):
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    row["inspection_operation"].pop(field)
    result = _build_model_assisted_expanded_output(
        "Raw.", [row], original_image_context=_TEST_ORIGINAL_CONTEXTS[id(row)])
    assert not result["claims"]
    assert len(result["unresolved"]) == 1
    assert reason in result["unresolved"][0]["admission_problems"]


def test_phase19_missing_complete_identity_keeps_dependent_positive_unresolved():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    operation = row["inspection_operation"]
    historical = {key: value for key, value in operation.items()
                  if key in TARGET_OPERATION_V2_FIELDS or key not in TARGET_OPERATION_V3_FIELDS}
    historical["operation_schema_version"] = 2
    historical["operation_id"] = target_operation_sha256(historical)
    historical["evidence_provenance_id"] = f"target:{historical['operation_id'][:24]}"
    row["inspection_operation"] = historical
    row["final_inspection_result"]["evidence"][0]["provenance_id"] = historical["evidence_provenance_id"]
    result = _build_model_assisted_expanded_output(
        "Raw.", [row], original_image_context=_TEST_ORIGINAL_CONTEXTS[id(row)])
    assert result["claims"] == []
    assert "historical operation schema v2 lacks complete original-image identity" in result["unresolved"][0]["admission_problems"]


def test_phase19_historical_v2_non_dependent_operation_remains_readable_without_identity_manufacture():
    row = _row("supported")
    operation = row["inspection_operation"]
    for field in set(TARGET_OPERATION_V3_FIELDS) - set(TARGET_OPERATION_V2_FIELDS):
        operation.pop(field, None)
    operation["operation_schema_version"] = 2
    operation["operation_id"] = target_operation_sha256(operation)
    operation["evidence_provenance_id"] = f"target:{operation['operation_id'][:24]}"
    row["image_sha256"] = operation["image_sha256"]
    result = row["final_inspection_result"]
    result["evidence"][0]["provenance_id"] = operation["evidence_provenance_id"]
    expanded = _build_model_assisted_expanded_output("Raw.", [row])
    assert len(expanded["claims"]) == 1
    assert expanded["claims"][0]["original_image_identity"] is None


def test_phase19_context_identity_change_with_recomputed_context_and_operation_hash_still_cannot_rebind_to_target():
    row = _semantic_row(K_ATTRIBUTE, "person", "red")
    context = _TEST_ORIGINAL_CONTEXTS[id(row)]
    forged = _mutate_context_identity(context, width=50, height=200)
    # The target operation is consistently rehashed with its recorded 100x100
    # identity and context fingerprint. Rehashing the alternate context cannot
    # rewrite that independent target-operation identity.
    _rehash(row)
    _phase18_reject(row, "original image context image_width does not match target operation", forged)


def _runtime_batch_inspection_rows(*, omit_last=False):
    image = Image.new("RGB", (64, 48), (220, 220, 220))
    original_context = OriginalImageEvidenceContext.from_image(image, [])
    model = _AdmissionBatchModel(omit_last=omit_last)
    usage = UsageTracker(max_calls=4)
    toolbox = Toolbox(generator=model, verifier=model, usage=usage,
                      verification_strategy="self", verification_prompt_version="phase26.1-test-v1")
    claims = [Claim("claim-red", "a red car is visible", K_OBJECT, "car", "car", candidate="original"),
              Claim("claim-box", "a blue box is visible", K_OBJECT, "box", "box", candidate="original")]
    run_uuid = "57ef0364-d99c-4721-a190-7d03d58f9e74"
    results = ClaimVerifier(toolbox).inspect_targets_batch(
        claims, InspectionContext(image, original_image_evidence_context=original_context),
        condition_id="E", run_uuid=run_uuid)
    assert usage.n_calls == 1
    rows = []
    for index, result in enumerate(results):
        claim = result["claim"]
        operation = dict(result["operation"])
        operation["batch_model_call_count"] = 1 if index == 0 else 0
        identity = original_context.target_identity_snapshot()
        rows.append({"claim": claim.text, "claim_id": claim.record_id,
                     "assertion_key": claim.assertion_key, "condition_id": "E",
                     "image_sha256": original_context.image_rgb_sha256,
                     "original_image_identity": identity, **identity,
                     "run_uuid": run_uuid, "machine_verdict": operation.get("machine_verdict"),
                     "visible_evidence": operation.get("visible_evidence"),
                     "explanation": operation.get("explanation"),
                     "limitations": operation.get("limitations"),
                     "region_xyxy": operation.get("region_xyxy"),
                     "response_sha256": operation.get("response_sha256"),
                     "model_id": operation["model_id"], "model_family": operation["model_family"],
                     "provider": operation["provider"],
                     "verification_prompt_version": operation["verification_prompt_version"],
                     "dependency_schema_version": 2,
                     "subject_dependency": operation.get("subject_dependency"),
                     "object_dependency": operation.get("object_dependency"),
                     "verification_result": operation["verification_result"],
                     "inspection_operation": operation,
                     "final_inspection_result": (result["claim_verdict"].to_dict()
                                                  if result["claim_verdict"] is not None else None)})
    return rows, original_context


def test_phase26_1_authentic_batch_response_is_admitted_with_exact_original_image_provenance():
    rows, context = _runtime_batch_inspection_rows()
    result = _build_model_assisted_expanded_output(
        "Raw caption stays verbatim.", rows, original_image_context=context)
    assert len(result["claims"]) == 2, [row["admission_problems"] for row in result["unresolved"]]
    assert not result["unresolved"]
    assert all(claim["independent"] is False and claim["verified"] is False
               for claim in result["claims"])
    assert [claim["claim"] for claim in result["claims"]] == [row["claim"] for row in rows]
    assert all(claim["original_image_identity"]["image_width"] == 64
               for claim in result["claims"])


def test_phase26_1_missing_batch_assessment_does_not_block_valid_sibling_or_become_evidence():
    rows, context = _runtime_batch_inspection_rows(omit_last=True)
    result = _build_model_assisted_expanded_output(
        "Raw.", rows, original_image_context=context)
    assert [claim["claim"] for claim in result["claims"]] == [rows[0]["claim"]]
    assert len(result["unresolved"]) == 1
    assert result["unresolved"][0]["claim"] == rows[1]["claim"]
    assert result["unresolved"][0]["operation_status"] == "missing_assessment"
    assert "no assessment" in result["unresolved"][0]["inspection_error"]


@pytest.mark.parametrize("mutation,reason", [
    ("drop_outer_image_identity", "row image_width does not preserve batch operation metadata"),
    ("alter_request_id", "batch request IDs are missing, duplicated, or out of sequence"),
    ("alter_claim_binding", "batch request is not bound to the serialized claim"),
    ("omit_batch_member", "batch membership is incomplete or batch_size is inconsistent"),
    ("alter_response_outcome", "batch response integrity digest is missing or inconsistent"),
    ("double_call_count", "batch_model_call_count must record exactly one shared model call"),
])
def test_phase26_1_batch_admission_rejects_metadata_loss_and_claim_binding_mismatch(mutation, reason):
    import copy

    rows, context = _runtime_batch_inspection_rows()
    rows = copy.deepcopy(rows)
    if mutation == "drop_outer_image_identity":
        rows[0].pop("image_width")
    elif mutation == "alter_request_id":
        rows[1]["inspection_operation"]["opaque_request_id"] = "claim_01"
    elif mutation == "alter_claim_binding":
        rows[0]["claim"] = "a cat is visible"
    elif mutation == "alter_response_outcome":
        rows[0]["inspection_operation"]["visible_evidence"] = "different evidence"
        rows[0]["visible_evidence"] = "different evidence"
    else:
        if mutation == "omit_batch_member":
            rows = rows[:1]
        else:
            rows[1]["inspection_operation"]["batch_model_call_count"] = 1
    result = _build_model_assisted_expanded_output(
        "Raw.", rows, original_image_context=context)
    expected_admitted = 1 if mutation == "drop_outer_image_identity" else 0
    assert len(result["claims"]) == expected_admitted
    assert result["unresolved"]
    assert any(reason in unresolved["admission_problems"]
               for unresolved in result["unresolved"])


@pytest.mark.parametrize("coords,reason", [
    ([1, 1, 1, 2], "non_positive_width"), ([1, 2, 3, 2], "non_positive_height"),
    ([-1, 0, 2, 2], "negative_coordinate"), ([0, 0, 11, 2], "exceeds_image_width"),
    ([0, 0, 2, 11], "exceeds_image_height"), ([0, 0, float("nan"), 2], "non_finite_coordinate"),
    ([True, 0, 2, 2], "invalid_coordinate_type"), ([0, 0, 2], "invalid_coordinate_count"),
])
def test_phase18_central_geometry_helper_returns_stable_reasons(coords, reason):
    assert bbox_geometry_error(coords, 10, 10) == reason
