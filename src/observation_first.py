"""Neutral-question, original-image observation for the Standard CPU development path.

The verifier receives image-grounded questions, not the assertion or its asserted
value. Claim comparison happens locally after the observation is returned. This
is model-assisted evidence and is never human ground truth or independent Qwen
evidence.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .claim_verifier import (
    TARGET_INSPECTION_POLICY_VERSION,
    assert_blind,
    batch_claim_binding_sha256,
    family_of,
)
from .text_matching import STOP, TextMatcher, answers_unclear, color_family, lemma, tokens
from .vision_models import extract_json
from .vision_types import (
    Claim,
    ClaimVerdict,
    Evidence,
    K_ACTION,
    K_ATTRIBUTE,
    K_COUNT,
    K_OBJECT,
    K_RELATION,
    K_SCENE,
    K_TEXT,
    SUPPORTED,
    UNCERTAIN,
    UNSUPPORTED,
    BudgetExceeded,
    OriginalImageEvidenceContext,
    VLMError,
    canonical_original_image_identity,
    target_operation_sha256,
    short,
)


OBSERVATION_FIRST_PROMPT_VERSION = "development-neutral-observation-first-v1"
OBSERVATION_FIRST_POLICY_ID = "tavci-neutral-probe-comparison-v1"
OBSERVATION_FIRST_PROMPT = """You are a visual observer. Inspect the supplied original image and answer each neutral observation question using only visible pixels. The questions are not claims. Do not decide whether any assertion is true or false, do not infer an expected answer, and do not use outside knowledge or another caption. If the image does not support a clear answer, say uncertain. Be concise and report what is visibly observable.

Return only JSON with this exact top-level shape: {\"observations\":[{\"request_id\":\"the supplied opaque ID\",\"observed_value\":\"short direct answer, or uncertain\",\"visual_observation\":\"brief visible image evidence, or why unclear\",\"uncertainty\":\"brief limitation or empty string\",\"confidence\":null}]}. Include exactly one observation for each request_id. Do not include a verdict, a claim, a ranking, a suspicion, or a selector identity. Confidence is an uncalibrated estimate from 0 to 1 or null."""


_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12,
}
_RELATION_GROUPS = {
    "left": {"left", "leftward"},
    "right": {"right", "rightward"},
    "above": {"above", "over", "top"},
    "below": {"below", "under", "beneath"},
    "front": {"front", "ahead"},
    "behind": {"behind", "back"},
}
_OPPOSITE_RELATIONS = {
    "left": "right", "right": "left", "above": "below", "below": "above",
    "front": "behind", "behind": "front",
}


def _descriptor(text: str, claim: Claim) -> str:
    """Keep entity cues while removing asserted-value words from the probe."""
    forbidden = {lemma(word) for word in tokens(claim.value) if word not in STOP}
    forbidden |= {lemma(word) for qualifier in claim.qualifiers
                  for word in tokens(qualifier) if word not in STOP
                  and lemma(word) in forbidden}
    joined = " ".join([*(str(q) for q in claim.qualifiers), str(text or "")])
    words = re.findall(r"[\w'-]+", joined, flags=re.UNICODE)
    kept = [word for word in words if lemma(word) not in forbidden]
    return " ".join(kept).strip() or "object"


def neutral_probe_for_claim(claim: Claim) -> str:
    """Create one question that omits the claim text and asserted value."""
    subject = _descriptor(claim.subject, claim)
    obj = _descriptor(claim.object, claim)
    if claim.kind == K_ATTRIBUTE:
        prop = (claim.property_name or "").casefold().replace("_", " ").strip()
        if color_family(claim.value) is not None or prop in {"color", "colour", "hue"}:
            question = f"What colour is the {subject}?"
        elif prop in {"shape", "category", "object category"}:
            question = f"What shape or object category is visibly identifiable for the {subject}?"
        else:
            safe_prop = prop if prop and len(prop) <= 32 else "appearance"
            question = f"What {safe_prop} is visibly observable for the {subject}?"
    elif claim.kind == K_COUNT:
        question = f"How many distinct {subject} are visible?"
    elif claim.kind == K_RELATION:
        question = f"Where is the {subject} relative to the {obj}?"
    elif claim.kind == K_ACTION:
        question = f"What action, if any, is the {subject} performing?"
    elif claim.kind == K_TEXT:
        descriptor = "the " + subject if claim.subject and claim.subject != "text" else "the image"
        question = f"What text, if any, is clearly legible on {descriptor}?"
    elif claim.kind == K_SCENE:
        question = "Describe the visible setting and background in neutral terms."
    elif claim.kind == K_OBJECT:
        # An open object inventory avoids asking the model to confirm the named class.
        question = "List the distinct visible object categories using concise noun phrases."
    else:
        question = "Describe the directly visible details relevant to this image."
    assert_blind(question, claim)
    return question


def _integer_value(text: str) -> Optional[int]:
    values = []
    for match in re.finditer(r"(?<!\w)(\d{1,3}|[a-z]+)(?!\w)", str(text or "").casefold()):
        token = match.group(1)
        if token.isdigit():
            values.append(int(token))
        elif token in _NUMBER_WORDS:
            values.append(_NUMBER_WORDS[token])
    unique = set(values)
    return next(iter(unique)) if len(unique) == 1 else None


def _relation_family(text: str) -> Optional[str]:
    words = {lemma(token) for token in tokens(text)}
    hits = [family for family, terms in _RELATION_GROUPS.items() if words & terms]
    return hits[0] if len(hits) == 1 else None


def compare_observation_with_claim(claim: Claim, observed_value: str,
                                   visual_observation: str,
                                   matcher: Optional[TextMatcher] = None) -> Tuple[str, str]:
    """Conservatively compare an image observation with the local assertion."""
    matcher = matcher or TextMatcher()
    observed = str(observed_value or "").strip()
    evidence = str(visual_observation or "").strip()
    if not observed or not evidence or answers_unclear(observed):
        return UNCERTAIN, "neutral image probe did not produce a clear observation"

    if claim.kind == K_ATTRIBUTE and (color_family(claim.value) is not None
                                      or claim.property_name.casefold() in {"color", "colour", "hue"}):
        expected = color_family(claim.value)
        colors = {color_family(word) for word in tokens(observed)} - {None}
        if expected and len(colors) == 1:
            actual = next(iter(colors))
            return ((SUPPORTED, f"neutral colour observation matched {actual}") if actual == expected
                    else (UNSUPPORTED, f"neutral colour observation was {actual}, not {expected}"))
        return UNCERTAIN, "neutral colour observation was missing or ambiguous"

    if claim.kind == K_COUNT:
        expected = _integer_value(claim.value or claim.quantifier)
        actual = _integer_value(observed)
        if expected is not None and actual is not None:
            return ((SUPPORTED, f"neutral count observation matched {actual}") if actual == expected
                    else (UNSUPPORTED, f"neutral count observation was {actual}, not {expected}"))
        return UNCERTAIN, "neutral count observation did not contain one unambiguous number"

    expected_text = claim.value or claim.subject
    if claim.kind == K_RELATION:
        expected_relation = _relation_family(expected_text)
        actual_relation = _relation_family(observed)
        if expected_relation and actual_relation == expected_relation:
            return SUPPORTED, f"neutral spatial observation matched {expected_relation}"
        if expected_relation and actual_relation == _OPPOSITE_RELATIONS.get(expected_relation):
            return UNSUPPORTED, f"neutral spatial observation indicated {actual_relation}, not {expected_relation}"

    agreement = matcher.agreement(expected_text, observed)
    if agreement >= 0.8:
        return SUPPORTED, "neutral observation matched the asserted value"
    if matcher.conflicts(expected_text, observed):
        return UNSUPPORTED, "neutral observation conflicts with the asserted value"
    if claim.kind == K_OBJECT:
        return UNCERTAIN, "the object category was not explicitly established by the open inventory"
    return UNCERTAIN, "neutral observation did not resolve the assertion"


def inspect_targets_observation_first_batch(verifier: Any, claims: Sequence[Claim], ctx: Any, *,
                                            condition_id: str, run_uuid: str,
                                            dependencies: Optional[Mapping[str, Mapping[str, Any]]] = None,
                                            max_claims: int = 8) -> List[Dict[str, Any]]:
    """Run one original-image request over neutral probes and bind observations locally."""
    if len(claims) > max_claims:
        raise ValueError(f"target batch contains {len(claims)} claims; configured maximum is {max_claims}")
    if len({claim.record_id for claim in claims}) != len(claims):
        raise ValueError("target batch requires unique claim record IDs")
    try:
        normalized_run_uuid = str(uuid.UUID(str(run_uuid)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("target batch requires a valid run UUID") from exc

    model, _same_family = verifier._verifier()
    rgb = ctx.image.convert("RGB")
    image_identity = canonical_original_image_identity(rgb)
    if image_identity != ctx.original_image_identity:
        raise RuntimeError("original image changed after InspectionContext identity was captured")
    derived_context = OriginalImageEvidenceContext.from_image(rgb, ctx.detections)
    trusted_context = ctx.original_image_evidence_context or derived_context
    if (trusted_context.context_id != derived_context.context_id
            or trusted_context.original_image_identity_sha256 != image_identity.sha256
            or trusted_context.image_rgb_sha256 != image_identity.pixel_sha256):
        raise RuntimeError("InspectionContext provenance is stale for the original image")

    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    probes = [neutral_probe_for_claim(claim) for claim in claims]
    request_rows = [{"request_id": f"observation_{index:02d}", "probe_question": probe}
                    for index, probe in enumerate(probes, 1)]
    prompt = OBSERVATION_FIRST_PROMPT + "\n\nObservation questions JSON:\n" + json.dumps(
        request_rows, ensure_ascii=False, separators=(",", ":"))
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    batch_call_id = hashlib.sha256(
        f"{normalized_run_uuid}:{condition_id}:{prompt_hash}".encode("utf-8")).hexdigest()
    model_id = getattr(model, "model_id", "") if model is not None else ""
    provider = getattr(model, "provider", "") if model is not None else ""
    family = family_of(model) if model is not None else ""
    revision = getattr(model, "revision", None) if model is not None else None
    model_identity = dict(getattr(model, "checkpoint_identity", {}) or {}) if model is not None else {}
    strategy = getattr(verifier.tb, "verification_strategy", None) or "self"
    prompt_version = OBSERVATION_FIRST_PROMPT_VERSION
    matcher = getattr(verifier, "m", None)

    def base(claim: Claim, request_id: str, probe: str) -> Dict[str, Any]:
        dependency = dict((dependencies or {}).get(claim.record_id, {}))
        data = {
            "operation_schema_version": 3, "namespace": "target_specific",
            "condition_id": condition_id,
            "operation_type": "original_image_neutral_observation_batch",
            "run_uuid": normalized_run_uuid, "claim_id": claim.id,
            "assertion_key": claim.assertion_key,
            "subject_dependency": dependency.get("subject_dependency"),
            "object_dependency": dependency.get("object_dependency"),
            "policy_version": OBSERVATION_FIRST_POLICY_ID,
            "prompt_sha256": prompt_hash, "model_id": model_id, "provider": provider,
            "model_family": family, "model_revision": revision,
            "model_identity": model_identity, "verification_strategy": strategy,
            "verification_prompt_version": prompt_version, "timestamp_utc": stamp,
            "image_sha256": image_identity.pixel_sha256,
            "original_image_identity_schema": image_identity.schema,
            "original_image_identity_sha256": image_identity.sha256,
            "image_width": image_identity.width, "image_height": image_identity.height,
            "image_color_representation": image_identity.color_representation,
            "original_image_context_id": trusted_context.context_id,
            "assessment_method": "neutral_probe_external_comparison",
            "probe_question": probe,
            "probe_sha256": hashlib.sha256(probe.encode("utf-8")).hexdigest(),
            "cache_hit": False, "independent": False,
        }
        return {**data,
                "operation_id": target_operation_sha256(data),
                "batch_call_id": batch_call_id,
                "opaque_request_id": request_id,
                "batch_size": len(claims), "shared_batch_call": True,
                "batch_request_binding_sha256": batch_claim_binding_sha256(
                    batch_call_id=batch_call_id, request_id=request_id,
                    run_uuid=normalized_run_uuid, claim_id=claim.record_id,
                    assertion_key=claim.assertion_key, claim_text=claim.text)}

    def unresolved(claim: Claim, request_id: str, probe: str, status: str,
                   reason: str, *, invoked: bool = False, sent: Optional[bool] = False,
                   response_hash: Optional[str] = None, latency: Optional[float] = None) -> Dict[str, Any]:
        op = base(claim, request_id, probe)
        op.update(status=status, execution_status=status, inspection_attempted=True,
                   target_specific_request_invoked=invoked, target_specific_request_sent=sent,
                   successful_target_specific_calls=0, inspection_completed=False,
                   machine_verdict=None, resolution_status="unresolved_" + status,
                   evidence_provenance_id=f"target:{op['operation_id'][:24]}",
                   evidence_view="original", batch_request_received=response_hash is not None,
                   batch_response_received=response_hash is not None,
                   batch_assessment_received=False, response_sha256=response_hash,
                   request_latency_ms=latency, error=reason,
                   verification_result={"schema": "tavci_model_verification_result_v3",
                       "claim_id": claim.record_id, "verifier_model_id": model_id,
                       "verifier_revision": revision, "model_identity": model_identity,
                       "strategy": strategy, "verdict": None, "confidence": None,
                       "observed_value": None, "visible_evidence": None,
                       "probe_question": probe, "timestamp_utc": stamp,
                       "prompt_version": prompt_version, "prompt_sha256": prompt_hash,
                       "execution_status": status, "error": reason, "human_annotation": None})
        return {"claim": claim, "operation": op, "claim_verdict": None,
                "status": status, "error": reason, "request_id": request_id}

    if model is None:
        return [unresolved(c, row["request_id"], probe, "verifier_unavailable",
                           "no configured VQA-capable verifier")
                for c, row, probe in zip(claims, request_rows, probes)]
    if (bool(getattr(model, "remote", False))
            or not bool(getattr(model, "local", False))
            and not bool(getattr(model, "simulated", False))
            or not {"vqa", "json"} <= set(getattr(model, "capabilities", ()))):
        return [unresolved(c, row["request_id"], probe, "verifier_configuration_invalid",
                           "observation-first inspection requires an explicitly local VQA+JSON verifier")
                for c, row, probe in zip(claims, request_rows, probes)]
    try:
        verifier.tb.usage.check()
        response = verifier.tb.call(model, [rgb], prompt, stage="verification", json_mode=True,
                                    max_tokens=min(1800, 180 + 180 * len(claims)), temperature=0.0,
                                    purpose="targeted_claim_observation_probe")
    except BudgetExceeded as exc:
        return [unresolved(c, row["request_id"], probe, "budget_exhausted", short(str(exc), 200))
                for c, row, probe in zip(claims, request_rows, probes)]
    except VLMError as exc:
        message = f"{type(exc).__name__}: {short(str(exc), 200)}"
        return [unresolved(c, row["request_id"], probe, "provider_failed", message,
                           invoked=True, sent=None)
                for c, row, probe in zip(claims, request_rows, probes)]

    latency = getattr(response, "latency_ms", None)
    response_hash = hashlib.sha256(response.text.encode("utf-8")).hexdigest()
    parsed = extract_json(response.text)
    rows = parsed.get("observations") if isinstance(parsed, Mapping) else None
    if not isinstance(rows, list):
        return [unresolved(c, row["request_id"], probe, "invalid_response",
                           "neutral-observation response did not contain an observations array",
                           invoked=True, sent=True, response_hash=response_hash, latency=latency)
                for c, row, probe in zip(claims, request_rows, probes)]
    expected_ids = {row["request_id"] for row in request_rows}
    by_id: Dict[str, List[Mapping[str, Any]]] = {}
    unknown_ids = []
    for row in rows:
        if not isinstance(row, Mapping) or not isinstance(row.get("request_id"), str):
            continue
        if row["request_id"] not in expected_ids:
            unknown_ids.append(row["request_id"])
        else:
            by_id.setdefault(row["request_id"], []).append(row)

    results: List[Dict[str, Any]] = []
    for index, (claim, request_row, probe) in enumerate(zip(claims, request_rows, probes), 1):
        request_id = request_row["request_id"]
        matches = by_id.get(request_id, [])
        if len(matches) != 1:
            why = ("neutral observation missing for request ID" if not matches
                   else "duplicate neutral observations for request ID")
            results.append(unresolved(claim, request_id, probe, "invalid_response", why,
                                      invoked=True, sent=True, response_hash=response_hash, latency=latency))
            continue
        row = matches[0]
        observed = row.get("observed_value")
        visual = row.get("visual_observation")
        uncertainty = row.get("uncertainty", "")
        confidence = row.get("confidence")
        valid = ("verdict" not in row and isinstance(observed, str) and bool(observed.strip())
                 and isinstance(visual, str) and bool(visual.strip())
                 and isinstance(uncertainty, str)
                 and (confidence is None or (not isinstance(confidence, bool)
                     and isinstance(confidence, (int, float)) and math.isfinite(float(confidence))
                     and 0 <= float(confidence) <= 1)))
        if not valid:
            results.append(unresolved(claim, request_id, probe, "invalid_response",
                "neutral observation failed schema validation or included a model verdict",
                invoked=True, sent=True, response_hash=response_hash, latency=latency))
            continue
        verdict, comparison_reason = compare_observation_with_claim(claim, observed, visual, matcher)
        machine_verdict = ("supported" if verdict == SUPPORTED else
                           "contradicted_unsupported" if verdict == UNSUPPORTED else "uncertain")
        operation = base(claim, request_id, probe)
        evidence = Evidence(
            family=f"vlm:{family}", kind="targeted_original_image_neutral_observation",
            direction=1 if verdict == SUPPORTED else -1 if verdict == UNSUPPORTED else 0,
            strength=0.0, detail=f"neutral probe={probe}; observed={observed}; visual observation={visual}; "
                                 f"comparison={comparison_reason}; uncertainty={uncertainty}",
            model_id=model_id, independent=False, view="original",
            simulated=bool(getattr(response, "simulated", False)),
            provenance_id=f"target:{operation['operation_id'][:24]}",
            original_image_identity=trusted_context.target_identity_snapshot())
        dependencies_row = dict((dependencies or {}).get(claim.record_id, {}))
        claim_verdict = ClaimVerdict(
            claim, verdict, False, 0.0, 0.0, [evidence],
            rationale=f"observation-first same-family model comparison: {comparison_reason}; not human ground truth",
            subject_dependency=dependencies_row.get("subject_dependency") or {},
            object_dependency=dependencies_row.get("object_dependency"),
            original_image_identity=trusted_context.target_identity_snapshot())
        operation.update(
            status="completed", execution_status="completed", inspection_attempted=True,
            target_specific_request_invoked=True, target_specific_request_sent=True,
            successful_target_specific_calls=1 if index == 1 else 0,
            batch_request_received=True, batch_response_received=True,
            batch_assessment_received=True, inspection_completed=True,
            machine_verdict=machine_verdict,
            resolution_status="unresolved_same_family_machine_output",
            evidence_provenance_id=evidence.provenance_id, evidence_view="original",
            independent=False, simulated=bool(getattr(response, "simulated", False)),
            request_latency_ms=latency, response_sha256=response_hash,
            observed_value=observed, visible_evidence=visual,
            explanation=comparison_reason, limitations=uncertainty,
            confidence=confidence,
            verification_result={
                "schema": "tavci_model_verification_result_v3",
                "claim_id": claim.record_id, "verifier_model_id": model_id,
                "verifier_revision": revision, "model_identity": model_identity,
                "strategy": strategy, "verdict": machine_verdict,
                "confidence": confidence, "observed_value": observed,
                "visible_evidence": visual, "probe_question": probe,
                "comparison_reason": comparison_reason, "uncertainty": uncertainty,
                "timestamp_utc": stamp, "prompt_version": prompt_version,
                "prompt_sha256": prompt_hash, "execution_status": "completed",
                "error": None, "human_annotation": None})
        results.append({"claim": claim, "operation": operation,
                        "claim_verdict": claim_verdict, "status": "completed",
                        "error": None, "request_id": request_id})
    if unknown_ids:
        for result in results:
            result["operation"]["unknown_response_ids"] = unknown_ids
            result["operation"]["response_integrity_warning"] = "unknown response IDs were ignored"
    return results
