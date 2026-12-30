"""Separate, explicitly non-independent model-assisted caption addendum."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from collections import Counter
from typing import Any, Dict, Iterable, Mapping

from .claim_verifier import (TARGET_INSPECTION_BATCH_PROMPT, TARGET_INSPECTION_POLICY_VERSION,
                             TARGET_INSPECTION_PROMPT, batch_claim_binding_sha256,
                             batch_response_integrity_sha256)
from .text_matching import (TextMatcher, canonical_endpoint_text,
                            visual_evidence_is_nontrivial)
from .vision_types import (BBox, Claim, Detection, K_OBJECT, OriginalImageEvidenceContext,
                           OriginalImageDetectionRecord, TARGET_OPERATION_V2_FIELDS,
                           TARGET_OPERATION_V3_FIELDS, ORIGINAL_IMAGE_COLOR_REPRESENTATION,
                           ORIGINAL_IMAGE_IDENTITY_SCHEMA, _ORIGINAL_CONTEXT_ISSUER,
                           bbox_geometry_error, normalize_detection_label,
                           original_image_context_sha256, original_image_identity_sha256_from_parts,
                           target_operation_sha256)


_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_POLICY_VERSION = "original-claim-inspection-v1"
_OPERATION_V1_FIELDS = (
    "namespace", "condition_id", "operation_type", "run_uuid", "claim_id", "assertion_key",
    "subject_dependency", "policy_version", "prompt_sha256", "model_id", "provider",
    "model_family", "image_sha256",
)
_OPERATION_V2_FIELDS = TARGET_OPERATION_V2_FIELDS
_OPERATION_V3_FIELDS = TARGET_OPERATION_V3_FIELDS
_HASH_FIELDS = {"assertion_key", "prompt_sha256", "image_sha256"}
_DEPENDENT_SUBJECT_KINDS = {"attribute", "action", "relation", "count"}


def _string_array(value: Any, *, allow_empty: bool = False) -> bool:
    return (isinstance(value, list) and (allow_empty or bool(value))
            and all(isinstance(item, str) and item for item in value))


def _reconstruct_claim(raw: Any) -> Claim | None:
    if not isinstance(raw, Mapping):
        return None
    version = raw.get("claim_schema_version", 1)
    if type(version) is not int or version not in (1, 2, 3):
        return None
    for key in ("id", "text", "kind", "subject", "value", "object", "candidate",
                "entity_id", "property_name"):
        if not isinstance(raw.get(key), str):
            return None
    if ("object_entity_id" in raw and not isinstance(raw.get("object_entity_id"), str)):
        return None
    qualifiers = raw.get("qualifiers", ())
    if not isinstance(qualifiers, (list, tuple)) or any(not isinstance(item, str) for item in qualifiers):
        return None
    if type(raw.get("polarity", 1)) not in (int, float):
        return None
    try:
        claim = Claim.from_dict(raw)
        # Evaluate canonical fields inside the guarded block. Claim.from_dict
        # intentionally remains a lightweight compatibility loader.
        _ = claim.canonical_representation
        _ = claim.record_id
        _ = claim.assertion_key
        return claim
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, RecursionError):
        return None


def _valid_linked_endpoint(value: Any, role: str, *, aggregate: bool = False) -> bool:
    if (not isinstance(value, Mapping) or value.get("dependency_schema_version") != 2
            or type(value.get("endpoint_identity_schema_version")) is not int
            or value.get("endpoint_identity_schema_version") != 1):
        return False
    if (value.get("endpoint_role") != role or value.get("original_image") is not True
            or value.get("evidence_view") != "original"):
        return False
    if aggregate:
        ids = value.get("base_object_record_ids")
        return (value.get("status") == "linked_aggregate"
                and value.get("association_method") == "unique_base_assertion_aggregate_count"
                and isinstance(value.get("endpoint_text"), str) and bool(value.get("endpoint_text", "").strip())
                and isinstance(ids, list) and bool(ids)
                and all(isinstance(item, str) and item for item in ids)
                and isinstance(value.get("base_object_assertions"), list)
                and bool(value.get("base_object_assertions")))
    required_text = ("association_method", "endpoint_text", "evidence_region_id")
    if any(not isinstance(value.get(key), str) or not value.get(key).strip() for key in required_text):
        return False
    base_ids = value.get("base_object_record_ids")
    detection_ids = value.get("detection_ids")
    candidate_detections = value.get("candidate_detection_ids")
    candidate_regions = value.get("candidate_region_ids")
    return (value.get("status") == "linked"
            and value.get("dependency_schema_version") == 2
            and isinstance(base_ids, list) and bool(base_ids)
            and all(isinstance(item, str) and item for item in base_ids)
            and isinstance(detection_ids, list) and bool(detection_ids)
            and all(isinstance(item, str) and item for item in detection_ids)
            and isinstance(candidate_detections, list) and bool(candidate_detections)
            and all(isinstance(item, str) and item for item in candidate_detections)
            and isinstance(candidate_regions, list) and candidate_regions == [value.get("evidence_region_id")]
            and isinstance(value.get("base_object_assertions"), list)
            and bool(value.get("base_object_assertions"))
            and isinstance(value.get("linked_detection_records"), list)
            and bool(value.get("linked_detection_records")))


def _canonical_base_claim(raw: Any) -> Claim | None:
    claim = _reconstruct_claim(raw)
    if claim is None:
        return None
    assert isinstance(raw, Mapping)
    if (raw.get("record_id") != claim.record_id
            or raw.get("assertion_key") != claim.assertion_key
            or raw.get("canonical_representation") != claim.canonical_representation):
        return None
    return claim


def _original_context_problems(context: Any, expected_operation: Mapping[str, Any]
                                ) -> tuple[list[str], dict[str, OriginalImageDetectionRecord]]:
    """Validate the independent immutable context and index its detector records."""
    problems: list[str] = []
    records_by_id: dict[str, OriginalImageDetectionRecord] = {}
    if not isinstance(context, OriginalImageEvidenceContext):
        return ["missing_original_image_context"], records_by_id
    if context._issuer_token is not _ORIGINAL_CONTEXT_ISSUER:
        problems.append("malformed_original_image_context")
    if context.view_id != "original":
        problems.append("transformed_view_context_rejected")
    if not isinstance(context.image_rgb_sha256, str) or not _SHA256.fullmatch(context.image_rgb_sha256):
        problems.append("malformed_original_image_context_hash")
    if context.image_rgb_sha256 != expected_operation.get("image_sha256"):
        problems.append("image_hash_mismatch")
    if type(context.image_width) is not int or type(context.image_height) is not int or min(
            context.image_width, context.image_height) <= 0:
        problems.append("invalid_image_dimensions")
    if context.image_color_representation != ORIGINAL_IMAGE_COLOR_REPRESENTATION:
        problems.append("invalid_image_color_representation")
    if context.original_image_identity_schema != ORIGINAL_IMAGE_IDENTITY_SCHEMA:
        problems.append("unsupported_original_image_identity_schema")
    if (not isinstance(context.original_image_identity_sha256, str)
            or not _SHA256.fullmatch(context.original_image_identity_sha256)):
        problems.append("malformed_original_image_identity")
    try:
        recomputed_identity = original_image_identity_sha256_from_parts(
            context.image_rgb_sha256, context.image_width, context.image_height,
            context.image_color_representation, context.original_image_identity_schema)
    except (TypeError, ValueError, OverflowError):
        recomputed_identity = None
        problems.append("malformed_original_image_identity")
    if context.original_image_identity_sha256 != recomputed_identity:
        problems.append("original_image_identity_digest_mismatch")
    for context_key, operation_key in (
            ("original_image_identity_schema", "original_image_identity_schema"),
            ("original_image_identity_sha256", "original_image_identity_sha256"),
            ("image_width", "image_width"), ("image_height", "image_height"),
            ("image_color_representation", "image_color_representation"),
            ("context_id", "original_image_context_id")):
        if getattr(context, context_key) != expected_operation.get(operation_key):
            problems.append(f"original image context {context_key} does not match target operation")
    if not isinstance(context.detections, tuple):
        problems.append("malformed_original_detection_list")
        return problems, records_by_id

    context_records = []
    seen_ids: dict[str, OriginalImageDetectionRecord] = {}
    seen_identity = set()
    for record in context.detections:
        if not isinstance(record, OriginalImageDetectionRecord):
            problems.append("malformed_original_detection_record")
            continue
        if (not isinstance(record.label, str) or not record.label.strip()
                or not isinstance(record.normalized_label, str)
                or record.normalized_label != normalize_detection_label(record.label)
                or not isinstance(record.detection_id, str) or not record.detection_id
                or not isinstance(record.region_id, str) or not record.region_id
                or not isinstance(record.entity_id, str) or not isinstance(record.source, str)
                or not record.source.strip() or type(record.simulated) is not bool
                or record.view_id != "original"):
            problems.append("malformed_original_detection_record")
            continue
        geometry_problem = bbox_geometry_error(record.box, context.image_width, context.image_height)
        if geometry_problem:
            problems.append(geometry_problem)
            continue
        try:
            detection = Detection(record.label, BBox(*record.box), source=record.source,
                                  simulated=record.simulated, entity_id=record.entity_id)
        except (TypeError, ValueError, OverflowError):
            problems.append("malformed_original_detection_record")
            continue
        if (detection.region_id != record.region_id or detection.detection_id != record.detection_id):
            problems.append("original_context_detection_identity_mismatch")
        prior = seen_ids.get(record.detection_id)
        if prior is not None:
            if prior != record:
                problems.append("conflicting_duplicate_detection")
            else:
                problems.append("duplicate_original_detection_record")
        else:
            seen_ids[record.detection_id] = record
        identity = (record.detection_id, record.region_id, record.normalized_label,
                    record.box, record.entity_id, record.simulated)
        if identity in seen_identity:
            problems.append("duplicate_original_detection_record")
        seen_identity.add(identity)
        records_by_id.setdefault(record.detection_id, record)
        context_records.append({"label": record.label, "normalized_label": record.normalized_label,
                                "detection_id": record.detection_id, "region_id": record.region_id,
                                "box": list(record.box), "entity_id": record.entity_id,
                                "source": record.source, "simulated": record.simulated})

    try:
        expected_context_id = original_image_context_sha256(
            image_rgb_sha256=context.image_rgb_sha256,
            identity_sha256=context.original_image_identity_sha256,
            identity_schema=context.original_image_identity_schema,
            width=context.image_width, height=context.image_height,
            color_representation=context.image_color_representation,
            view_id=context.view_id, detections=context_records)
    except (TypeError, ValueError, KeyError, OverflowError):
        expected_context_id = None
        problems.append("malformed_original_image_context")
    if context.context_id != expected_context_id:
        problems.append("original_image_context_identity_mismatch")
    # A single physical region with incompatible explicit identities is ambiguous.
    by_region: dict[str, set[str]] = {}
    for record in context.detections:
        if isinstance(record, OriginalImageDetectionRecord) and record.entity_id:
            by_region.setdefault(record.region_id, set()).add(record.entity_id)
    if any(len(entities) > 1 for entities in by_region.values()):
        problems.append("conflicting_duplicate_detection")
    return list(dict.fromkeys(problems)), records_by_id


def _endpoint_binding_problems(claim: Claim, dependency: Mapping[str, Any], role: str,
                               *, aggregate: bool = False,
                               trusted_records: Mapping[str, OriginalImageDetectionRecord] | None = None,
                               image_width: int = 0, image_height: int = 0) -> list[str]:
    """Bind a serialized dependency to its reconstructed claim endpoint and source records."""
    problems: list[str] = []
    claim_text = claim.subject if role == "subject" else claim.object
    claim_entity = claim.entity_id if role == "subject" else claim.object_entity_id
    endpoint_text = dependency.get("endpoint_text")
    prefix = f"{role}"
    if (not isinstance(claim_text, str) or not claim_text.strip()
            or not isinstance(endpoint_text, str) or not endpoint_text.strip()
            or canonical_endpoint_text(claim_text) != canonical_endpoint_text(endpoint_text)):
        problems.append(f"{prefix} endpoint text does not match reconstructed claim {prefix}")

    requested = dependency.get("requested_entity_id")
    resolved = dependency.get("base_object_entity_id")
    if claim_entity:
        if requested != claim_entity or resolved != claim_entity:
            problems.append(f"{prefix} dependency entity identity does not match reconstructed claim")
    elif requested not in (None, ""):
        problems.append(f"{prefix} dependency invents an entity ID absent from reconstructed claim")

    raw_bases = dependency.get("base_object_assertions")
    if not isinstance(raw_bases, list) or not raw_bases:
        problems.append(f"{prefix} dependency lacks a canonical linked base-object assertion")
        bases: list[Claim] = []
    else:
        bases = []
        for raw in raw_bases:
            base = _canonical_base_claim(raw)
            if base is None:
                problems.append(f"{prefix} dependency contains an invalid base-object assertion snapshot")
                continue
            if (base.kind != K_OBJECT or base.qualifiers or base.property_name == "category"
                    or canonical_endpoint_text(base.subject) != canonical_endpoint_text(endpoint_text)
                    or canonical_endpoint_text(base.value) != canonical_endpoint_text(endpoint_text)
                    or base.object):
                problems.append(f"{prefix} linked base-object assertion is incompatible with reconstructed claim endpoint")
            bases.append(base)

    base_ids = dependency.get("base_object_record_ids")
    candidate_base_ids = dependency.get("candidate_base_object_record_ids")
    snapshot_ids = sorted(base.record_id for base in bases)
    if (not _string_array(base_ids) or sorted(base_ids) != snapshot_ids
            or len(base_ids) != len(set(base_ids))):
        problems.append(f"{prefix} base-object record IDs do not match canonical assertion snapshots")
    if not _string_array(candidate_base_ids) or sorted(candidate_base_ids) != snapshot_ids:
        problems.append(f"{prefix} candidate base-object IDs do not match linked assertion snapshots")
    expected_single = snapshot_ids[0] if len(snapshot_ids) == 1 else None
    if dependency.get("base_object_record_id") != expected_single:
        problems.append(f"{prefix} singular base-object record ID is inconsistent")

    base_entities = {base.entity_id for base in bases if base.entity_id}
    if len(base_entities) > 1:
        problems.append(f"{prefix} linked base-object assertions have conflicting entity identities")
    if claim_entity and any(base.entity_id != claim_entity for base in bases):
        problems.append(f"{prefix} linked base-object assertion entity identity conflicts with claim")
    expected_resolved = next(iter(base_entities)) if len(base_entities) == 1 else None
    if resolved != expected_resolved:
        problems.append(f"{prefix} resolved base-object entity ID is inconsistent with assertion snapshots")
    expected_candidates = sorted(base_entities | ({requested} if isinstance(requested, str) and requested else set()))
    candidate_entities = dependency.get("candidate_entity_ids")
    if not _string_array(candidate_entities, allow_empty=True) or sorted(candidate_entities) != expected_candidates:
        problems.append(f"{prefix} candidate entity IDs do not match assertion snapshots")

    if aggregate:
        if dependency.get("association_method") != "unique_base_assertion_aggregate_count":
            problems.append("count dependency does not use the image-level aggregate association")
        if dependency.get("evidence_region_id") not in (None, ""):
            problems.append("count aggregate dependency unexpectedly claims a per-instance evidence region")
        if dependency.get("linked_detection_records") not in (None, []):
            problems.append("count aggregate dependency unexpectedly contains per-instance linked detections")
        if claim_entity:
            problems.append("count aggregate dependency cannot establish an explicit instance entity ID")
        return problems

    raw_detections = dependency.get("linked_detection_records")
    if not isinstance(raw_detections, list) or not raw_detections:
        problems.append(f"{prefix} dependency lacks original-image detection snapshots")
        return problems
    detections: list[Detection] = []
    for raw in raw_detections:
        if not isinstance(raw, Mapping):
            problems.append(f"{prefix} dependency contains a malformed detection snapshot")
            continue
        label, box = raw.get("label"), raw.get("box")
        entity_id = raw.get("entity_id", "")
        if (not isinstance(label, str) or not label.strip() or not isinstance(box, list)
                or not isinstance(entity_id, str) or not isinstance(raw.get("source"), str)
                or not raw.get("source", "").strip() or raw.get("simulated") is not False
                or raw.get("evidence_view") != "original" or raw.get("original_image") is not True):
            problems.append(f"{prefix} dependency contains an incomplete detection snapshot")
            continue
        geometry_problem = bbox_geometry_error(box, image_width, image_height)
        if geometry_problem:
            problems.append(geometry_problem)
            continue
        try:
            detection = Detection(label=label, box=BBox(*box), entity_id=entity_id)
        except (TypeError, ValueError, OverflowError):
            problems.append(f"{prefix} dependency contains an invalid detection box")
            continue
        if raw.get("region_id") != detection.region_id or raw.get("detection_id") != detection.detection_id:
            problems.append(f"{prefix} detection snapshot hashes do not match its label and original region")
        raw_detection_id = raw.get("detection_id")
        trusted = (trusted_records or {}).get(raw_detection_id) if isinstance(raw_detection_id, str) else None
        if trusted is None:
            problems.append("detection_not_in_original_context")
        else:
            if (trusted.region_id != raw.get("region_id") or trusted.region_id != detection.region_id
                    or tuple(trusted.box) != tuple(detection.box.to_list())):
                problems.append("region_identity_mismatch")
            if trusted.normalized_label != normalize_detection_label(label):
                problems.append("detection_not_in_original_context")
            if trusted.entity_id != entity_id:
                problems.append("entity_identity_mismatch")
            if (trusted.source != raw.get("source") or trusted.simulated is not (raw.get("simulated") is True)
                    or trusted.view_id != raw.get("evidence_view") or trusted.view_id != "original"):
                problems.append("detection_not_in_original_context")
        if TextMatcher().agreement(endpoint_text, label) < 0.8:
            problems.append(f"{prefix} original-image detection label is incompatible with endpoint")
        detections.append(detection)
    detection_ids = sorted(detection.detection_id for detection in detections)
    if len(detection_ids) != len(set(detection_ids)):
        problems.append(f"{prefix} dependency repeats a linked detection ID")
    for field in ("detection_ids", "candidate_detection_ids"):
        values = dependency.get(field)
        if not _string_array(values) or sorted(values) != detection_ids:
            problems.append(f"{prefix} {field} does not match original-image detection snapshots")
    regions = sorted({d.region_id for d in detections})
    if (regions != [dependency.get("evidence_region_id")]
            or dependency.get("candidate_region_ids") != regions):
        problems.append(f"{prefix} original-image region IDs do not match linked detections")
    detection_entities = {d.entity_id for d in detections if d.entity_id}
    expected_identity = claim_entity or expected_resolved
    if expected_identity and any(d.entity_id != expected_identity for d in detections):
        problems.append(f"{prefix} linked detection entity identity conflicts with claim/base assertion")
    elif not expected_identity and len(detection_entities) > 1:
        problems.append(f"{prefix} linked detections carry conflicting entity identities")
    if trusted_records:
        matcher = TextMatcher()
        context_matches = [record for record in trusted_records.values()
                           if matcher.agreement(endpoint_text, record.label) >= 0.8
                           and (not expected_identity or record.entity_id == expected_identity)]
        context_regions = {record.region_id for record in context_matches}
        if len(context_regions) > 1:
            problems.append(f"{prefix} endpoint has multiple original-image regions without a unique association")
    return problems


def _operation_identity_snapshot(operation: Mapping[str, Any]) -> dict[str, Any]:
    return {"image_sha256": operation.get("image_sha256"),
            "original_image_identity_schema": operation.get("original_image_identity_schema"),
            "original_image_identity_sha256": operation.get("original_image_identity_sha256"),
            "image_width": operation.get("image_width"),
            "image_height": operation.get("image_height"),
            "image_color_representation": operation.get("image_color_representation"),
            "original_image_context_id": operation.get("original_image_context_id")}


def _batch_group_problems(rows: list[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Validate shared batch membership, exact prompt contents, and per-claim mapping."""
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    problems_by_id: dict[str, list[str]] = {}
    for row in rows:
        operation = row.get("inspection_operation")
        if not isinstance(operation, Mapping) or operation.get("operation_type") != "original_image_target_inspection_batch":
            continue
        batch_id = operation.get("batch_call_id")
        if not isinstance(batch_id, str) or not _SHA256.fullmatch(batch_id):
            problems_by_id.setdefault(str(operation.get("operation_id", "")), []).append(
                "batch_call_id is missing or invalid")
            continue
        grouped.setdefault(batch_id, []).append(row)

    for batch_id, members in grouped.items():
        ops = [row.get("inspection_operation") for row in members]
        first = ops[0]
        group_problems: list[str] = []
        sizes = [op.get("batch_size") for op in ops]
        if (not sizes or any(type(size) is not int or size <= 0 for size in sizes)
                or len(set(sizes)) != 1 or sizes[0] != len(members)):
            group_problems.append("batch membership is incomplete or batch_size is inconsistent")
        for field in ("run_uuid", "condition_id", "prompt_sha256", "response_sha256",
                      "verification_prompt_version", "model_id", "provider", "model_family",
                      "image_sha256", "original_image_identity_sha256", "original_image_context_id"):
            values = [op.get(field) for op in ops]
            if any(value != values[0] for value in values[1:]):
                group_problems.append(f"batch members disagree on {field}")
        request_rows: list[dict[str, str]] = []
        ordered = sorted(members, key=lambda row: str(
            (row.get("inspection_operation") or {}).get("opaque_request_id", "")))
        expected_ids = [f"claim_{index:02d}" for index in range(1, len(members) + 1)]
        actual_ids = [(row.get("inspection_operation") or {}).get("opaque_request_id") for row in ordered]
        if actual_ids != expected_ids:
            group_problems.append("batch request IDs are missing, duplicated, or out of sequence")
        for row in ordered:
            op = row.get("inspection_operation") or {}
            text = row.get("claim")
            claim_id = row.get("claim_id")
            assertion_key = row.get("assertion_key")
            request_id = op.get("opaque_request_id")
            if not all(isinstance(value, str) and value for value in
                       (text, claim_id, assertion_key, request_id)):
                group_problems.append("batch claim-to-request binding fields are missing")
                continue
            expected_binding = batch_claim_binding_sha256(
                batch_call_id=batch_id, request_id=request_id,
                run_uuid=str(op.get("run_uuid", "")), claim_id=claim_id,
                assertion_key=assertion_key, claim_text=text)
            if op.get("batch_request_binding_sha256") != expected_binding:
                group_problems.append("batch request is not bound to the serialized claim")
            request_rows.append({"request_id": request_id, "claim": text})
            if (op.get("shared_batch_call") is not True
                    or op.get("batch_response_received") is not True
                    or op.get("batch_request_received") is not True
                    or type(op.get("batch_assessment_received")) is not bool):
                group_problems.append("batch response does not prove receipt of a well-formed shared response")
            if op.get("unknown_response_ids"):
                group_problems.append("batch response contains unrequested assessment IDs")
            if type(op.get("successful_target_specific_calls")) is not int:
                group_problems.append("batch successful call accounting is malformed")
        prompt_hash = first.get("prompt_sha256")
        if request_rows and len(request_rows) == len(members):
            prompt = TARGET_INSPECTION_BATCH_PROMPT + "\n\nClaims JSON:\n" + json.dumps(
                request_rows, ensure_ascii=False, separators=(",", ":"))
            expected_prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            if prompt_hash != expected_prompt_hash:
                group_problems.append("batch prompt hash does not match its ordered claim payload")
        run_uuid = first.get("run_uuid")
        if isinstance(run_uuid, str) and isinstance(prompt_hash, str):
            condition_id = first.get("condition_id")
            expected_batch_id = hashlib.sha256(
                f"{run_uuid}:{condition_id}:{prompt_hash}".encode()).hexdigest()
            if batch_id != expected_batch_id:
                group_problems.append("batch_call_id does not match run UUID and prompt hash")
        if any(type(op.get("successful_target_specific_calls")) is not int
               or op.get("successful_target_specific_calls") not in (0, 1) for op in ops):
            group_problems.append("batch per-target success accounting is malformed")
        call_counts = [op.get("batch_model_call_count") for op in ops]
        if (any(type(count) is not int or count < 0 for count in call_counts)
                or sum(count for count in call_counts if type(count) is int) != 1):
            group_problems.append("batch_model_call_count must record exactly one shared model call")
        for op in ops:
            try:
                expected_integrity = batch_response_integrity_sha256(op)
            except (TypeError, ValueError, OverflowError, RecursionError):
                expected_integrity = None
            if op.get("batch_response_integrity_sha256") != expected_integrity:
                group_problems.append("batch response integrity digest is missing or inconsistent")
        for op in ops:
            op_id = str(op.get("operation_id", ""))
            problems_by_id.setdefault(op_id, []).extend(group_problems)
    return problems_by_id


def _inspection_problems(row: Mapping[str, Any], operation: Mapping[str, Any],
                         result: Mapping[str, Any], evidence_rows: Any,
                         original_image_context: Any = None,
                         batch_group_problems: list[str] | None = None) -> list[str]:
    """Fail-closed validation of the target operation and both required endpoints."""
    problems: list[str] = []
    raw_claim = result.get("claim")
    claim = raw_claim if isinstance(raw_claim, Mapping) else {}
    if not isinstance(raw_claim, Mapping):
        problems.append("missing or malformed inspected claim object")

    schema_version = operation.get("operation_schema_version", 1)
    if type(schema_version) is not int or schema_version not in (1, 2, 3):
        problems.append("unsupported operation_schema_version")
        schema_version = 0
    fields = (_OPERATION_V3_FIELDS if schema_version == 3 else
              _OPERATION_V2_FIELDS if schema_version == 2 else
              _OPERATION_V1_FIELDS if schema_version == 1 else ())
    for key in fields:
        if key not in operation:
            problems.append(f"missing operation field: {key}")
    for key in fields:
        if key in {"subject_dependency", "object_dependency"}:
            value = operation.get(key)
            if value is not None and not isinstance(value, Mapping):
                problems.append(f"invalid operation field type: {key}")
        elif key == "operation_schema_version":
            if operation.get(key) != schema_version or type(operation.get(key)) is not int:
                problems.append("invalid operation_schema_version")
        elif schema_version == 3 and key in {"image_width", "image_height"}:
            if type(operation.get(key)) is not int or operation.get(key) <= 0:
                problems.append(f"invalid operation image dimension: {key}")
        elif key in operation and (not isinstance(operation[key], str) or not operation[key].strip()):
            problems.append(f"missing or invalid operation field: {key}")
    hash_fields = set(_HASH_FIELDS)
    if schema_version == 3:
        hash_fields.update({"original_image_identity_sha256", "original_image_context_id"})
    for key in hash_fields:
        if not isinstance(operation.get(key), str) or not _SHA256.fullmatch(operation.get(key, "")):
            problems.append(f"missing or invalid operation hash field: {key}")
    if schema_version == 3:
        if operation.get("original_image_identity_schema") != ORIGINAL_IMAGE_IDENTITY_SCHEMA:
            problems.append("unsupported original_image_identity_schema")
        if operation.get("image_color_representation") != ORIGINAL_IMAGE_COLOR_REPRESENTATION:
            problems.append("invalid image_color_representation")
        try:
            computed_identity = original_image_identity_sha256_from_parts(
                operation.get("image_sha256"), operation.get("image_width"),
                operation.get("image_height"), operation.get("image_color_representation"),
                operation.get("original_image_identity_schema"))
        except (TypeError, ValueError, OverflowError):
            computed_identity = None
        if operation.get("original_image_identity_sha256") != computed_identity:
            problems.append("operation original image identity digest is inconsistent")

    operation_id = operation.get("operation_id")
    evidence_id = operation.get("evidence_provenance_id")
    if not isinstance(operation_id, str) or not _SHA256.fullmatch(operation_id):
        problems.append("operation_id must be exactly 64 hexadecimal characters")
    if not isinstance(evidence_id, str) or not evidence_id:
        problems.append("missing evidence_provenance_id")
    elif isinstance(operation_id, str) and evidence_id != f"target:{operation_id[:24]}":
        problems.append("inconsistent evidence_provenance_id")

    row_claim_id = row.get("claim_id")
    if (not isinstance(row_claim_id, str) or not row_claim_id
            or operation.get("claim_id") != claim.get("id")
            or claim.get("record_id") != row_claim_id):
        problems.append("missing or inconsistent claim_id")
    assertion_key = row.get("assertion_key")
    if (not isinstance(assertion_key, str) or not _SHA256.fullmatch(assertion_key)
            or operation.get("assertion_key") != assertion_key
            or claim.get("assertion_key") != assertion_key):
        problems.append("missing or inconsistent assertion_key")
    try:
        canonical_claim = _reconstruct_claim(claim) if claim else None
    except (TypeError, ValueError, KeyError, AttributeError, OverflowError, RecursionError):
        canonical_claim = None
    if canonical_claim is None:
        problems.append("inspected claim cannot be reconstructed from its serialized schema")
    else:
        if canonical_claim.assertion_key != assertion_key:
            problems.append("assertion_key does not match the canonical serialized claim")
        if claim.get("canonical_representation") != canonical_claim.canonical_representation:
            problems.append("canonical_representation does not match the serialized claim fields")
        if claim.get("record_id") != canonical_claim.record_id or row.get("claim_id") != canonical_claim.record_id:
            problems.append("claim record_id does not match the canonical serialized claim")

    condition_id = operation.get("condition_id")
    if not isinstance(condition_id, str) or not condition_id:
        problems.append("missing condition_id")
    if row.get("condition_id") != condition_id:
        problems.append("row condition_id does not match target operation")
    image_hash = operation.get("image_sha256")
    if not isinstance(image_hash, str) or not _SHA256.fullmatch(image_hash):
        problems.append("missing or invalid original image pixel hash")
    if row.get("image_sha256") != image_hash:
        problems.append("row image_sha256 does not match target operation")
    if schema_version == 3:
        identity_snapshot = _operation_identity_snapshot(operation)
        for key in ("machine_verdict", "original_image_identity_schema", "original_image_identity_sha256",
                    "image_width", "image_height", "image_color_representation",
                    "original_image_context_id"):
            if row.get(key) != operation.get(key):
                problems.append(f"row {key} does not match target operation")
        if row.get("original_image_identity") != identity_snapshot:
            problems.append("row complete original-image identity does not match target operation")
        if result.get("original_image_identity") != identity_snapshot:
            problems.append("result complete original-image identity does not match target operation")
    run_uuid = operation.get("run_uuid")
    try:
        normalized_run_uuid = str(uuid.UUID(str(run_uuid)))
    except (ValueError, TypeError, AttributeError):
        normalized_run_uuid = ""
    if not normalized_run_uuid or normalized_run_uuid != run_uuid:
        problems.append("missing or invalid run_uuid")
    if schema_version in (2, 3) and row.get("run_uuid") != run_uuid:
        problems.append("row run_uuid does not match target operation")

    prompt_hash = operation.get("prompt_sha256")
    if not isinstance(prompt_hash, str) or not _SHA256.fullmatch(prompt_hash):
        problems.append("missing or invalid prompt_sha256")
    elif operation.get("operation_type") != "original_image_target_inspection_batch" and isinstance(claim.get("text"), str) and claim["text"]:
        expected_prompt_hash = hashlib.sha256(
            TARGET_INSPECTION_PROMPT.format(selected_claim=claim["text"]).encode("utf-8")).hexdigest()
        if prompt_hash != expected_prompt_hash:
            problems.append("prompt_sha256 does not match the frozen target prompt and claim")
    if (operation.get("policy_version") != _POLICY_VERSION
            or operation.get("policy_version") != TARGET_INSPECTION_POLICY_VERSION):
        problems.append("missing or inconsistent policy_version")
    if operation.get("evidence_view") != "original":
        problems.append("operation does not identify the original view")
    is_batch = operation.get("operation_type") == "original_image_target_inspection_batch"
    if (operation.get("namespace") != "target_specific"
            or operation.get("operation_type") not in {"original_image_target_inspection",
                                                        "original_image_target_inspection_batch"}):
        problems.append("operation is not a target-specific original-image inspection")
    if is_batch:
        if batch_group_problems is None:
            problems.append("batch operation is not part of a validated complete batch")
        else:
            problems.extend(batch_group_problems)
        if operation.get("batch_assessment_received") is not True:
            problems.append("target has no unique accepted assessment in the shared response")
        for key in ("original_image_identity_schema", "original_image_identity_sha256",
                    "image_width", "image_height", "image_color_representation",
                    "original_image_context_id", "visible_evidence", "explanation", "limitations",
                    "region_xyxy", "response_sha256", "model_id", "model_family", "provider",
                    "verification_prompt_version", "verification_result"):
            if row.get(key) != operation.get(key):
                problems.append(f"row {key} does not preserve batch operation metadata")
    elif operation.get("operation_type") != "original_image_target_inspection":
        problems.append("unknown target inspection operation type")
    if operation.get("independent") is not False or result.get("verified") is not False:
        problems.append("operation/result do not preserve independent=false and verified=false")

    kind = claim.get("kind")
    if not isinstance(kind, str):
        problems.append("inspected claim kind is missing or malformed")
        kind = ""
    object_text = claim.get("object")
    has_object_endpoint = isinstance(object_text, str) and bool(object_text.strip())
    dependent_subject = kind in _DEPENDENT_SUBJECT_KINDS
    object_required = kind == "relation" or (kind == "action" and has_object_endpoint)
    trusted_records: dict[str, OriginalImageDetectionRecord] = {}
    context_width = context_height = 0
    if schema_version == 3 or dependent_subject:
        context_problems, trusted_records = _original_context_problems(
            original_image_context, operation)
        problems.extend(context_problems)
        if isinstance(original_image_context, OriginalImageEvidenceContext):
            context_width, context_height = original_image_context.image_width, original_image_context.image_height
    if dependent_subject and schema_version == 2:
        problems.append("historical operation schema v2 lacks complete original-image identity")
    if schema_version == 3:
        target_evidence_rows = [e for e in evidence_rows if isinstance(e, Mapping)
                                and e.get("kind") == "targeted_original_image_inspection"]
        if not target_evidence_rows:
            problems.append("target evidence is missing complete original-image identity")
        for evidence_row in target_evidence_rows:
            if (evidence_row.get("original_image_identity") != identity_snapshot
                    or evidence_row.get("provenance_id") != evidence_id
                    or evidence_row.get("view") != "original"):
                problems.append("target evidence original-image identity does not match operation")
    subject_dependency = operation.get("subject_dependency")
    object_dependency = operation.get("object_dependency") if schema_version in (2, 3) else None
    if dependent_subject and schema_version not in (2, 3):
        problems.append("legacy operation lacks claim-bound endpoint identity evidence")
    if dependent_subject:
        if kind == "count":
            dependency_ok = (_valid_linked_endpoint(subject_dependency, "subject", aggregate=True)
                             if schema_version in (2, 3) else
                             isinstance(subject_dependency, Mapping)
                             and subject_dependency.get("status") == "linked_aggregate"
                             and bool(subject_dependency.get("base_object_record_ids")))
        else:
            dependency_ok = (_valid_linked_endpoint(subject_dependency, "subject")
                             if schema_version in (2, 3) else
                             isinstance(subject_dependency, Mapping)
                             and subject_dependency.get("status") == "linked"
                             and isinstance(subject_dependency.get("evidence_region_id"), str)
                             and bool(subject_dependency.get("evidence_region_id"))
                             and isinstance(subject_dependency.get("detection_ids"), list)
                             and bool(subject_dependency.get("detection_ids")))
        if not dependency_ok:
            problems.extend(("subject endpoint is unresolved or lacks original-region provenance",
                             "dependent claim has no unique linked original-image region"))
        if result.get("subject_dependency") != subject_dependency or row.get("subject_dependency") != subject_dependency:
            problems.append("subject dependency differs across row, operation and result")
        if canonical_claim is not None and isinstance(subject_dependency, Mapping):
            problems.extend(_endpoint_binding_problems(canonical_claim, subject_dependency, "subject",
                                                       aggregate=kind == "count",
                                                       trusted_records=trusted_records,
                                                       image_width=context_width, image_height=context_height))
    if object_required:
        if schema_version not in (2, 3) or not _valid_linked_endpoint(object_dependency, "object"):
            problems.extend(("required object endpoint is unresolved or lacks original-region provenance",
                             "dependent claim has no unique linked original-image region"))
        if result.get("object_dependency") != object_dependency or row.get("object_dependency") != object_dependency:
            problems.append("object dependency differs across row, operation and result")
        if canonical_claim is not None and isinstance(object_dependency, Mapping):
            problems.extend(_endpoint_binding_problems(canonical_claim, object_dependency, "object",
                                                       trusted_records=trusted_records,
                                                       image_width=context_width, image_height=context_height))
    elif schema_version in (2, 3):
        # Nullable object dependencies are part of the v2 hash and all serialized layers.
        if object_dependency is not None or row.get("object_dependency") is not None or result.get("object_dependency") is not None:
            problems.append("unexpected object dependency on a claim with no object endpoint")
        if result.get("subject_dependency") != subject_dependency or row.get("subject_dependency") != subject_dependency:
            problems.append("nullable subject dependency differs across row, operation and result")
        if result.get("dependency_schema_version") != 2 or row.get("dependency_schema_version") != 2:
            problems.append("dependency schema version is missing or inconsistent")
    if schema_version in (2, 3) and (result.get("dependency_schema_version") != 2
                                or row.get("dependency_schema_version") != 2):
        problems.append("dependency schema version is missing or inconsistent")
    if schema_version == 1 and object_required:
        problems.append("legacy operation lacks object endpoint provenance")

    if operation.get("provider") != "llama.cpp-local":
        problems.append("provider is not the local llama.cpp provider")
    model_id = operation.get("model_id")
    family = operation.get("model_family")
    if not isinstance(model_id, str) or "qwen" not in model_id.casefold():
        problems.append("model_id is not a Qwen model")
    if not isinstance(family, str) or "qwen" not in family.casefold():
        problems.append("model_family is not Qwen")
    if operation.get("status") != "completed" or operation.get("inspection_completed") is not True:
        problems.append("target operation is not completed")

    # None is a legitimate nullable value, not a reason to skip canonical hashing.
    if fields and all(key in operation for key in fields):
        try:
            if schema_version in (2, 3):
                expected = target_operation_sha256(operation)
            else:
                payload = {key: operation[key] for key in fields}
                expected = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        except (TypeError, ValueError, OverflowError, RecursionError):
            expected = None
        if not isinstance(operation_id, str) or operation_id != expected:
            problems.append("operation_id does not match the recorded operation fields")

    if (operation.get("target_specific_request_invoked") is not True
            or operation.get("target_specific_request_sent") is not True
            or operation.get("cache_hit") is not False
            or operation.get("reused_background_evidence") is not False
            or (not is_batch and operation.get("successful_target_specific_calls") != 1)):
        problems.append("target request is not proven fresh and successful")
    if operation.get("simulated") is not False:
        problems.append("target operation does not prove a non-simulated response")
    machine_verdict = row.get("machine_verdict")
    if not isinstance(machine_verdict, str):
        problems.append("machine verdict is missing or malformed")
        machine_verdict = ""
    expected_status = {"supported": "supported", "contradicted": "unsupported",
                       "uncertain": "uncertain", "not_assessable": "uncertain"}.get(machine_verdict)
    if (operation.get("machine_verdict") != row.get("machine_verdict")
            or result.get("status") != expected_status
            or not isinstance(operation.get("visible_evidence"), str)
            or not operation.get("visible_evidence", "").strip()
            or not isinstance(operation.get("limitations"), str)
            or not isinstance(operation.get("response_sha256"), str)
            or not _SHA256.fullmatch(str(operation.get("response_sha256", "")))):
        problems.append("structured target response is incomplete or inconsistent")
    expected_direction = {"supported": 1, "contradicted": -1,
                          "uncertain": 0, "not_assessable": 0}.get(machine_verdict)
    if expected_direction is None:
        problems.append("unknown machine verdict")

    if not isinstance(evidence_rows, list) or not evidence_rows:
        problems.append("missing original-view evidence row")
    elif any(not isinstance(e, Mapping) for e in evidence_rows):
        problems.append("malformed evidence row")
    else:
        evidence_id_rows = [e for e in evidence_rows if e.get("provenance_id") == evidence_id]
        if len(evidence_id_rows) != 1:
            problems.append("evidence provenance must identify exactly one evidence row")
        matching = [e for e in evidence_id_rows
                    if e.get("view") == "original" and e.get("independent") is False
                    and e.get("model_id") == model_id and e.get("family") == f"vlm:{family}"
                    and e.get("kind") == "targeted_original_image_inspection"]
        if len(matching) != 1:
            problems.append("no unique matching original-view same-family independent=false evidence")
        elif matching[0].get("simulated") is not False:
            problems.append("matching original-view evidence is simulated or lacks simulated=false")
        elif expected_direction is not None and (type(matching[0].get("direction")) is not int
                                                  or matching[0].get("direction") != expected_direction):
            problems.append("machine verdict contradicts targeted evidence direction")
        visible_evidence = operation.get("visible_evidence")
        expected_prefix = (f"machine verdict={row.get('machine_verdict')}; "
                           f"visible evidence: {visible_evidence}; limitations:")
        if (not isinstance(visible_evidence, str) or not visible_evidence.strip()
                or len(matching) != 1 or not isinstance(matching[0].get("detail"), str)
                or not matching[0]["detail"].startswith(expected_prefix)):
            problems.append("visible_evidence is blank or inconsistent with the recorded target evidence")

    if row.get("claim") != claim.get("text") or not isinstance(row.get("claim"), str) or not row.get("claim"):
        problems.append("claim text does not match inspected claim")
    visible_evidence = operation.get("visible_evidence")
    if (isinstance(row.get("claim"), str) and isinstance(visible_evidence, str)
            and visible_evidence.strip()
            and not visual_evidence_is_nontrivial(row["claim"], visible_evidence)):
        problems.append("visible evidence merely repeats the claim")
    if claim.get("claim_schema_version", 1) not in (1, 2, 3):
        problems.append("unsupported claim_schema_version")
    return problems


def build_model_assisted_expanded_output(raw_caption: str, targeted_inspections: Iterable[Mapping[str, Any]],
                                         *, original_image_context: OriginalImageEvidenceContext | None = None) -> Dict[str, Any]:
    """Keep raw generator text verbatim; admit only fully-provenanced Qwen positives."""
    if isinstance(targeted_inspections, Mapping):
        rows = [targeted_inspections]
    else:
        try:
            rows = list(targeted_inspections)
        except (TypeError, ValueError):
            rows = []
    operation_ids = [row.get("inspection_operation", {}).get("operation_id")
                     for row in rows if isinstance(row, Mapping)
                     and isinstance(row.get("inspection_operation"), Mapping)
                     and isinstance(row.get("inspection_operation", {}).get("operation_id"), str)
                     and row.get("inspection_operation", {}).get("operation_id")]
    duplicated_ids = {key for key, count in Counter(operation_ids).items() if count > 1}
    batch_problems = _batch_group_problems(rows)

    admitted: list[Dict[str, Any]] = []
    unresolved: list[Dict[str, Any]] = []
    excluded: list[Dict[str, Any]] = []
    for raw_row in rows:
        row = raw_row if isinstance(raw_row, Mapping) else {}
        raw_operation = row.get("inspection_operation")
        operation = raw_operation if isinstance(raw_operation, Mapping) else {}
        raw_result = row.get("final_inspection_result")
        if raw_result is None:
            raw_result = row.get("verdict")
        result = raw_result if isinstance(raw_result, Mapping) else {}
        raw_evidence = result.get("evidence")
        evidence_rows = raw_evidence if isinstance(raw_evidence, list) else []
        matching_original = [dict(e) for e in evidence_rows if isinstance(e, Mapping)
                             and e.get("view") == "original" and e.get("independent") is False]
        raw_views = row.get("source_view_ids")
        common = {
            "claim": row.get("claim") if isinstance(row.get("claim"), str) else "",
            "machine_verdict": (row.get("machine_verdict") or operation.get("machine_verdict")
                                if isinstance(row.get("machine_verdict") or operation.get("machine_verdict"), str)
                                else "unresolved"),
            "independent": False, "verified": False,
            "condition_id": operation.get("condition_id"),
            "operation_id": operation.get("operation_id"),
            "evidence_id": operation.get("evidence_provenance_id"),
            "model_id": operation.get("model_id"), "family": operation.get("model_family"),
            "provider": operation.get("provider"), "evidence": matching_original,
            "source_claim_id": row.get("claim_id"),
            "source_views": list(raw_views) if isinstance(raw_views, (list, tuple)) else [],
            "target_view": row.get("target_view"),
            "inspection_status": row.get("inspection_status"),
            "operation_status": operation.get("status"),
            "execution_status": operation.get("execution_status"),
            "inspection_error": operation.get("error"),
            "assertion_key": row.get("assertion_key"),
            "image_sha256": operation.get("image_sha256"),
            "original_image_identity": (_operation_identity_snapshot(operation)
                                         if operation.get("operation_schema_version") == 3 else None),
            "original_image_identity_schema": operation.get("original_image_identity_schema"),
            "original_image_identity_sha256": operation.get("original_image_identity_sha256"),
            "image_width": operation.get("image_width"), "image_height": operation.get("image_height"),
            "image_color_representation": operation.get("image_color_representation"),
            "original_image_context_id": operation.get("original_image_context_id"),
            "prompt_sha256": operation.get("prompt_sha256"),
            "policy_version": operation.get("policy_version"),
            "verification_prompt_version": operation.get("verification_prompt_version"),
            "visible_evidence": operation.get("visible_evidence"),
            "explanation": operation.get("explanation"), "limitations": operation.get("limitations"),
            "region_xyxy": operation.get("region_xyxy"),
            "response_sha256": operation.get("response_sha256"),
            "verification_result": operation.get("verification_result"),
            "operation_provenance": dict(operation),
            "subject_dependency": operation.get("subject_dependency"),
            "object_dependency": operation.get("object_dependency"),
        }
        problems: list[str] = []
        if not isinstance(raw_row, Mapping):
            problems.append("inspection row is not an object")
        if not isinstance(raw_operation, Mapping):
            problems.append("missing or malformed operation provenance")
        if not isinstance(raw_result, Mapping):
            problems.append("missing or malformed final inspection result")
        if isinstance(operation.get("operation_id"), str) and operation.get("operation_id") in duplicated_ids:
            problems.append("operation provenance is duplicated across target rows")
        if isinstance(operation.get("operation_id"), str) and isinstance(raw_result, Mapping):
            rows_with_evidence = [e for e in evidence_rows if isinstance(e, Mapping)
                                  and e.get("provenance_id") == operation.get("evidence_provenance_id")]
            if len(rows_with_evidence) > 1:
                problems.append("duplicated evidence provenance records")
        if isinstance(raw_row, Mapping) and isinstance(raw_operation, Mapping) and isinstance(raw_result, Mapping):
            problems.extend(_inspection_problems(row, operation, result, evidence_rows,
                                                 original_image_context=original_image_context,
                                                 batch_group_problems=batch_problems.get(
                                                     str(operation.get("operation_id", "")), [])))
        common["admission_problems"] = problems
        verdict = common["machine_verdict"].casefold() if isinstance(common["machine_verdict"], str) else "unresolved"
        if problems:
            unresolved.append(common)
        elif verdict == "supported":
            admitted.append(common)
        elif verdict == "contradicted":
            excluded.append(common)
        else:
            unresolved.append(common)

    safe_caption = raw_caption if isinstance(raw_caption, str) else ""
    lines = ["Model-assisted expanded caption ? same-family model-supported claims; not independently verified or human-confirmed.",
             "Original raw generated caption (verbatim):", safe_caption or "(no raw caption was produced)"]
    if admitted:
        lines.append("Additional original-image target assessments (machine-supported; independent=false; verified=false):")
        lines.extend(f"- {item['claim']} [model={item['model_id']}; family={item['family']}; "
                     f"operation={item['operation_id']}; evidence={item['evidence_id']}]" for item in admitted)
    else:
        lines.append("No target claim met the model-assisted admission rule.")
    if unresolved:
        lines.append("Unresolved target claims (not asserted):")
        lines.extend(f"- {item['claim']} [{item['machine_verdict']}; {', '.join(item['admission_problems']) or 'not a positive supported verdict'}]"
                     for item in unresolved)
    if excluded:
        lines.append("Contradicted target claims (excluded from asserted text):")
        lines.extend(f"- {item['claim']} [machine verdict: contradicted]" for item in excluded)
    return {"label": "same-family model-supported; not independently verified",
            "text": "\n\n".join(lines), "claims": admitted, "unresolved": unresolved,
            "excluded_contradicted": excluded, "used_for_primary_metrics": False}
