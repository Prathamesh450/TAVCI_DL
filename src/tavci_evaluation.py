"""Claim-level scoring helpers for paired TAVCI challenge evaluations.

Inputs must contain human-reviewed claim annotations and per-condition system
decisions. This module deliberately does not create labels or infer correctness.
"""
from __future__ import annotations

import json
import random
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence
from src.tavci_protocol import ANALYSIS_PLAN_RELATIVE_PATH, PROVENANCE_FIELDS, load_protocol_provenance


CONDITIONS = ("A", "B", "C", "D", "E", "F", "G", "H")
# Canonical labels follow docs/TAVCI_ANNOTATION_GUIDE.md and
# docs/TAVCI_FINAL_EXPERIMENT_PROTOCOL.md. Older exports remain readable via
# the aliases below; unresolved is an annotation-completeness state, not a truth.
FINAL_TRUTH = {"supported", "contradicted_unsupported", "ambiguous", "not_assessable"}
LEGACY_TRUTH_ALIASES = {
    "unsupported": "contradicted_unsupported",
    "not_visually_determinable": "not_assessable",
}
TRUTH = FINAL_TRUTH | {"unresolved"} | set(LEGACY_TRUTH_ALIASES)
DETERMINATE_TRUTH = {"supported", "contradicted_unsupported"}
DECISIONS = {"retain", "generalize", "reject", "abstain", "inspect"}


def normalize_truth(value: Any) -> str:
    """Return a canonical human truth label, preserving unresolved explicitly."""
    label = str(value or "").strip().lower()
    return LEGACY_TRUTH_ALIASES.get(label, label)


def _validate_prospective_analysis_settings(bootstrap_iterations: int, bootstrap_seed: int) -> None:
    """Prospective scorer settings must match the exact versioned analysis plan."""
    plan=json.loads(ANALYSIS_PLAN_RELATIVE_PATH.read_text(encoding="utf-8"))
    bootstrap=plan.get("bootstrap") or {}
    expected=(bootstrap.get("resamples"),bootstrap.get("seed"))
    if (bootstrap_iterations,bootstrap_seed)!=expected:
        raise ValueError("prospective scoring bootstrap settings must match the versioned analysis plan: "
            f"iterations={expected[0]}, seed={expected[1]}")


def _normalise_annotations(annotations: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for row in annotations:
        item = dict(row)
        item["truth"] = normalize_truth(item.get("truth"))
        rows.append(item)
    return rows


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: each row must be a JSON object")
            rows.append(row)
    return rows


def validate_records(annotations: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]],
                     *, require_protocol_provenance: bool = False) -> None:
    seen = set()
    annotation_hashes: Dict[str, str] = {}
    for row in annotations:
        image_id, claim_id, truth = row.get("image_id"), row.get("claim_id"), row.get("truth")
        key = (image_id, claim_id)
        if not image_id or not claim_id or truth not in TRUTH or key in seen:
            raise ValueError(f"invalid or duplicate annotation: {key!r}, truth={truth!r}")
        seen.add(key)
        digest = str(row.get("image_sha256") or "").strip().lower()
        if digest:
            prior = annotation_hashes.get(str(image_id))
            if prior is not None and prior != digest:
                raise ValueError(f"conflicting annotation image_sha256 for image_id {image_id!r}: {prior} != {digest}")
            annotation_hashes[str(image_id)] = digest
    pred_seen = set()
    image_condition_seen = set()
    annotation_images = {image_id for image_id, _ in seen}
    prediction_hashes: Dict[str, str] = {}
    provenance_fields = (PROVENANCE_FIELDS if require_protocol_provenance else (
        "annotation_protocol_id", "annotation_protocol_version", "annotation_protocol_sha256",
        "annotation_template_version", "annotation_template_sha256"))
    active_provenance=load_protocol_provenance() if require_protocol_provenance else None
    annotation_provenance: dict[str, dict[str, str]] = {}
    annotation_run_identity: dict[str, tuple[str, str]] = {}
    annotation_freeze_identity: dict[str, tuple[str, str]] = {}
    for annotation in annotations:
        image_key = str(annotation["image_id"])
        values = {field: str(annotation.get(field) or "").strip() for field in provenance_fields}
        if require_protocol_provenance and any(not value for value in values.values()):
            raise ValueError(f"prospective annotation lacks complete protocol/template/guide/analysis provenance for image {image_key!r}")
        if require_protocol_provenance and any(values[field]!=str(active_provenance[field]) for field in PROVENANCE_FIELDS):
            raise ValueError(f"prospective annotation protocol, template, guide, or analysis-plan identity is stale for image {image_key!r}")
        run_identity=(str(annotation.get("run_hash") or "").strip(),str(annotation.get("run_uuid") or "").strip())
        freeze_identity=(str(annotation.get("freeze_id") or "").strip(),str(annotation.get("freeze_sha256") or "").strip())
        if require_protocol_provenance and (not all(run_identity) or not str(annotation.get("freeze_id") or "").strip()
                or not str(annotation.get("freeze_sha256") or "").strip()):
            raise ValueError(f"prospective annotation lacks freeze or run identity for image {image_key!r}")
        if require_protocol_provenance:
            try:
                if not re.fullmatch(r"[0-9a-f]{64}",run_identity[0]) or str(uuid.UUID(run_identity[1]))!=run_identity[1]:
                    raise ValueError("bad run identity")
            except (ValueError,TypeError,AttributeError) as exc:
                raise ValueError(f"prospective annotation has malformed run identity for image {image_key!r}") from exc
            if (not re.fullmatch(r"[0-9a-f]{64}",freeze_identity[1])
                    or freeze_identity[0]!="tavci-freeze-v2-"+freeze_identity[1][:16]):
                raise ValueError(f"prospective annotation has malformed freeze identity for image {image_key!r}")
        if image_key in annotation_run_identity and annotation_run_identity[image_key]!=run_identity:
            raise ValueError(f"annotation rows mix run identities for image {image_key!r}")
        if image_key in annotation_freeze_identity and annotation_freeze_identity[image_key]!=freeze_identity:
            raise ValueError(f"annotation rows mix freeze identities for image {image_key!r}")
        annotation_run_identity[image_key]=run_identity
        annotation_freeze_identity[image_key]=freeze_identity
        prior = annotation_provenance.get(image_key)
        if prior is not None and prior != values:
            raise ValueError(f"conflicting annotation protocol/template provenance for image {image_key!r}")
        annotation_provenance[image_key] = values
    for row in predictions:
        image_id, condition = row.get("image_id"), row.get("condition")
        if condition not in CONDITIONS:
            raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
        if not image_id or image_id not in annotation_images:
            raise ValueError(f"prediction image has no human annotation: {image_id!r}")
        image_key = str(image_id)
        annotation_values = annotation_provenance.get(image_key, {})
        selection = row.get("target_selection") or {}
        if require_protocol_provenance and (not str(row.get("run_hash") or "").strip() or not str(row.get("run_uuid") or "").strip()):
            raise ValueError(f"prospective prediction lacks run_hash or run_uuid for image {image_key!r}")
        if require_protocol_provenance:
            prediction_run=(str(row.get("run_hash") or "").strip(),str(row.get("run_uuid") or "").strip())
            try:
                if not re.fullmatch(r"[0-9a-f]{64}",prediction_run[0]) or str(uuid.UUID(prediction_run[1]))!=prediction_run[1]:
                    raise ValueError("bad run identity")
            except (ValueError,TypeError,AttributeError) as exc:
                raise ValueError(f"prospective prediction has malformed run identity for image {image_key!r}") from exc
        if require_protocol_provenance and (str(row.get("run_hash") or "").strip(),str(row.get("run_uuid") or "").strip()) != annotation_run_identity.get(image_key):
            raise ValueError(f"annotation/prediction run identity mismatch for image {image_key!r}")
        for field in provenance_fields:
            annotation_value = str(annotation_values.get(field) or "")
            top_value = str(row.get(field) or "").strip()
            nested_value = str(selection.get(field) or "").strip()
            if require_protocol_provenance and (not top_value or not nested_value):
                raise ValueError(f"prospective prediction lacks top-level or nested {field} for image {image_key!r}")
            if require_protocol_provenance and (top_value!=str(active_provenance[field]) or nested_value!=str(active_provenance[field])):
                raise ValueError(f"prospective prediction has stale {field} for image {image_key!r}")
            if top_value and nested_value and top_value != nested_value:
                raise ValueError(f"prediction top-level/nested {field} mismatch for image {image_key!r}")
            prediction_value = top_value or nested_value
            if bool(annotation_value) != bool(prediction_value):
                raise ValueError(f"annotation/prediction {field} missing on one side for image {image_key!r}")
            if annotation_value and annotation_value != prediction_value:
                raise ValueError(f"annotation/prediction {field} mismatch for image {image_key!r}")
        digest = str(row.get("image_sha256") or "").strip().lower()
        if digest:
            prior = prediction_hashes.get(image_key)
            if prior is not None and prior != digest:
                raise ValueError(f"conflicting prediction image_sha256 for image_id {image_key!r}: {prior} != {digest}")
            prediction_hashes[image_key] = digest
            annotation_digest = annotation_hashes.get(image_key)
            if annotation_digest is not None and annotation_digest != digest:
                raise ValueError(f"image_sha256 mismatch for image_id {image_key!r}: annotation {annotation_digest} != prediction {digest}")
        image_condition = (image_id, condition)
        if image_condition in image_condition_seen:
            raise ValueError(f"duplicate prediction row for image/condition: {image_condition!r}")
        image_condition_seen.add(image_condition)
        if not isinstance(row.get("claims", []), list):
            raise ValueError(f"claims must be a list for {image_condition!r}")
        for claim in row.get("claims", []):
            claim_id, decision = claim.get("claim_id"), claim.get("decision")
            key = (image_id, condition, claim_id)
            if not image_id or not claim_id or decision not in DECISIONS or key in pred_seen:
                raise ValueError(f"invalid or duplicate prediction: {key!r}, decision={decision!r}")
            pred_seen.add(key)
            if (image_id, claim_id) not in seen:
                raise ValueError(f"prediction has no human annotation: {(image_id, claim_id)!r}")


def _metrics_for(rows: Sequence[tuple[str, Mapping[str, Any], Mapping[str, Any]]]) -> Dict[str, Any]:
    tp = fp = fn = tn = accepted = false_accept = false_reject = abstain = 0
    counts = {truth: 0 for truth in sorted(FINAL_TRUTH | {"unresolved"})}
    important_objects = omitted_important_objects = 0
    by_kind: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    for _, ann, pred in rows:
        truth, decision = ann["truth"], pred["decision"]
        counts[truth] += 1
        by_kind[str(ann.get("kind", "unspecified"))].append((ann, pred))
        if truth not in DETERMINATE_TRUTH:
            continue
        is_positive = truth == "supported"
        is_accepted = decision in {"retain", "generalize"}
        tp += int(is_positive and is_accepted)
        fp += int(truth == "contradicted_unsupported" and is_accepted)
        fn += int(is_positive and not is_accepted)
        tn += int(truth == "contradicted_unsupported" and not is_accepted)
        accepted += int(is_accepted)
        false_accept += int(truth == "contradicted_unsupported" and is_accepted)
        false_reject += int(is_positive and decision == "reject")
        abstain += int(decision in {"abstain", "inspect"})
        if ann.get("kind") == "object" and (ann.get("important_object") or ann.get("importance") == "high") and is_positive:
            important_objects += 1
            omitted_important_objects += int(not pred.get("mentioned", True))
    n = len(rows)
    binary_n = counts["supported"] + counts["contradicted_unsupported"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    type_accuracy = {}
    for kind in ("attribute", "relation", "text"):
        items = [(a, p) for a, p in by_kind.get(kind, []) if a["truth"] in DETERMINATE_TRUTH]
        correct = sum((p["decision"] in {"retain", "generalize"}) == (a["truth"] == "supported") for a, p in items)
        type_accuracy[{"attribute": "attribute_accuracy", "relation": "relation_accuracy", "text": "ocr_accuracy"}[kind]] = {
            "accuracy": correct / len(items) if items else None, "claims": len(items)}
    return {
        "claims": n,
        "binary_claims": binary_n,
        "truth_counts": counts,
        "claim_precision": precision,
        "claim_recall": recall,
        "claim_f1": 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else 0.0 if precision == 0 or recall == 0 else None,
        "unsupported_claim_rate": fp / accepted if accepted else None,
        "hallucination_rate": fp / accepted if accepted else None,
        "important_object_omission_rate": omitted_important_objects / important_objects if important_objects else None,
        "important_objects": important_objects,
        "false_accept_rate": false_accept / sum(1 for _, a, _ in rows if a["truth"] == "contradicted_unsupported") if any(a["truth"] == "contradicted_unsupported" for _, a, _ in rows) else None,
        "false_reject_rate": false_reject / sum(1 for _, a, _ in rows if a["truth"] == "supported") if any(a["truth"] == "supported" for _, a, _ in rows) else None,
        "abstention_rate": abstain / binary_n if binary_n else None,
        **type_accuracy,
        "per_category": {kind: {
            "claims": len(items),
            "binary_claims": sum(a["truth"] in DETERMINATE_TRUTH for a, _ in items),
            "excluded_ambiguous": sum(a["truth"] == "ambiguous" for a, _ in items),
            "excluded_not_assessable": sum(a["truth"] == "not_assessable" for a, _ in items),
            "unresolved": sum(a["truth"] == "unresolved" for a, _ in items),
            "accuracy": (sum((p["decision"] in {"retain", "generalize"}) == (a["truth"] == "supported")
                             for a, p in items if a["truth"] in DETERMINATE_TRUTH) /
                         sum(a["truth"] in DETERMINATE_TRUTH for a, _ in items))
                        if any(a["truth"] in DETERMINATE_TRUTH for a, _ in items) else None,
            "accepted_correct": sum(a["truth"] == "supported" and p["decision"] in {"retain", "generalize"} for a, p in items),
            "unsupported_accepted": sum(a["truth"] == "contradicted_unsupported" and p["decision"] in {"retain", "generalize"} for a, p in items)}
            for kind, items in sorted(by_kind.items())},
    }


def _target_metrics_for_image(image_id: str, prediction: Mapping[str, Any],
                              labels: Mapping[tuple[str, str], Mapping[str, Any]]) -> Dict[str, Any]:
    """Score one selector against the frozen human labels.

    The primary endpoint follows the final protocol: ambiguous/not-assessable
    selected claims remain in the fixed selected-slot denominator. Missing or
    unresolved labels make the whole image-selector score incomplete.
    """
    selection = prediction.get("target_selection") or {}
    selected = selection.get("selected_claims") or []
    eligible = selection.get("eligible_claims") or []
    selected_n = len(selected)
    declared_k = selection.get("target_claim_limit_k")
    if declared_k is None:
        # Historical predictions may not record K; retain their recorded slot
        # count, while current protocol runs must use the explicit frozen K.
        denominator_k = selected_n
    else:
        if isinstance(declared_k, bool):
            raise ValueError(f"invalid target_claim_limit_k for image {image_id!r}: {declared_k!r}")
        try:
            denominator_k = int(declared_k)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid target_claim_limit_k for image {image_id!r}: {declared_k!r}") from exc
        if denominator_k < 1 or str(denominator_k) != str(declared_k).strip():
            raise ValueError(f"invalid target_claim_limit_k for image {image_id!r}: {declared_k!r}")
        if selected_n > denominator_k:
            raise ValueError(f"selected target count {selected_n} exceeds K={denominator_k} for image {image_id!r}")
    selected_ids = [str(row.get("claim_id", "")) for row in selected]
    if any(not claim_id for claim_id in selected_ids):
        raise ValueError(f"selected target is missing claim_id for image {image_id!r}")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError(f"duplicate selected target claim_id for image {image_id!r}")
    eligible_ids = [str(row.get("claim_id", "")) for row in eligible]
    if len(eligible_ids) != len(set(eligible_ids)):
        raise ValueError(f"duplicate eligible-pool claim_id for image {image_id!r}")
    if selected_ids and not eligible_ids:
        raise ValueError(f"selected targets cannot be verified because the frozen eligible pool is missing for image {image_id!r}")
    if not set(selected_ids).issubset(set(eligible_ids)):
        outside_pool = sorted(set(selected_ids) - set(eligible_ids))
        raise ValueError(f"selected targets are outside the frozen eligible pool for image {image_id!r}: {outside_pool}")
    calls = sum(int(row.get("calls_used", 0) or 0) for row in selected)
    latency = sum(float(row.get("inspection_latency_ms", 0.0) or 0.0) for row in selected)
    completed = sum(bool(row.get("inspection_completed")) for row in selected)
    resolved = sum(bool(row.get("inspection_resolved")) for row in selected)

    selected_labels = [(row, labels.get((image_id, str(row.get("claim_id", ""))))) for row in selected]
    unscored = [str(row.get("claim_id", "")) for row, ann in selected_labels
                if ann is None or normalize_truth(ann.get("truth")) == "unresolved"]
    finalized = [(row, ann, normalize_truth(ann.get("truth"))) for row, ann in selected_labels
                 if ann is not None and normalize_truth(ann.get("truth")) in FINAL_TRUTH]
    complete = (denominator_k > 0 and selected_n == denominator_k and not unscored
                and len(finalized) == selected_n)

    unsupported = sum(truth == "contradicted_unsupported" for _, _, truth in finalized)
    supported_new_flags = [str(ann.get("supported_and_missing_from_original_caption", "")).strip().lower()
                           for _, ann, truth in finalized if truth == "supported"]
    supported_new_metadata_complete = all(flag in {"yes", "no", "not_applicable"} for flag in supported_new_flags)
    supported_new = sum(truth == "supported" and
                        str(ann.get("supported_and_missing_from_original_caption", "")).strip().lower() == "yes"
                        for _, ann, truth in finalized)
    ambiguous = sum(truth == "ambiguous" for _, _, truth in finalized)
    not_assessable = sum(truth == "not_assessable" for _, _, truth in finalized)
    determinate_n = sum(truth in DETERMINATE_TRUTH for _, _, truth in finalized)

    # Coverage requires complete adjudication of the full eligible pool. Otherwise
    # an apparently small denominator could be caused by missing human labels.
    eligible_labels = [(str(row.get("claim_id", "")), labels.get((image_id, str(row.get("claim_id", "")))))
                       for row in eligible]
    eligible_unscored = [claim_id for claim_id, ann in eligible_labels
                         if ann is None or normalize_truth(ann.get("truth")) == "unresolved"]
    eligible_finalized = [(claim_id, normalize_truth(ann.get("truth")))
                          for claim_id, ann in eligible_labels
                          if ann is not None and normalize_truth(ann.get("truth")) in FINAL_TRUTH]
    eligible_coverage_complete = bool(eligible) and not eligible_unscored and len(eligible_finalized) == len(eligible)
    eligible_unsupported = {claim_id for claim_id, truth in eligible_finalized
                            if truth == "contradicted_unsupported"}
    selected_unsupported = {str(row.get("claim_id", "")) for row, ann, truth in finalized
                            if truth == "contradicted_unsupported"}

    return {
        "strategy": selection.get("strategy"),
        "eligible_claim_count": len(eligible),
        "selected_claim_count": selected_n,
        "primary_denominator_k": denominator_k,
        "primary_denominator_source": ("target_claim_limit_k" if declared_k is not None
                                        else "legacy_selected_claim_count_no_k_metadata"),
        "selected_count_matches_k": selected_n == denominator_k,
        "missing_selected_slots": max(0, denominator_k - selected_n),
        "selected_annotated_count": selected_n - len(unscored),
        "selected_scored_count": len(finalized),
        "selected_determinate_count": determinate_n,
        "selected_ambiguous_count": ambiguous,
        "selected_not_assessable_count": not_assessable,
        "selected_unscored_count": len(unscored),
        "unscored_target_claim_ids": unscored,
        "primary_score_status": "complete" if complete else ("no_selected_claims" if selected_n == 0 else "incomplete"),
        "unsupported_claim_count_at_k": unsupported if complete else None,
        "unsupported_claim_yield_at_k": unsupported / denominator_k if complete else None,
        "unsupported_claim_yield_at_k_determinate_only": (unsupported / determinate_n
            if complete and determinate_n else None),
        "supported_new_detail_count_at_k": supported_new if complete and supported_new_metadata_complete else None,
        "supported_new_detail_yield_at_k": (supported_new / selected_n
            if complete and supported_new_metadata_complete else None),
        "supported_new_detail_metadata_complete": supported_new_metadata_complete,
        "ambiguous_selected_rate_at_k": ambiguous / denominator_k if complete else None,
        "not_assessable_selected_rate_at_k": not_assessable / denominator_k if complete else None,
        "target_coverage_at_k": (len(selected_unsupported & eligible_unsupported) / len(eligible_unsupported)
            if complete and eligible_coverage_complete and eligible_unsupported else None),
        "eligible_annotation_complete": eligible_coverage_complete,
        "eligible_unscored_claim_ids": eligible_unscored,
        "eligible_unsupported_count": len(eligible_unsupported) if eligible_coverage_complete else None,
        "selected_unsupported_eligible_count": len(selected_unsupported & eligible_unsupported) if eligible_coverage_complete else None,
        "human_determinability_rate": determinate_n / selected_n if selected_n else None,
        "inspection_completion_rate": completed / selected_n if selected_n else None,
        "inspection_resolution_rate": resolved / selected_n if selected_n else None,
        "inspection_resolved_of_completed_rate": resolved / completed if completed else None,
        "inspection_completed_count": completed,
        "inspection_resolved_count": resolved,
        "actual_targeted_calls": calls,
        "actual_targeted_latency_ms": round(latency, 3),
        "target_claim_limit_k": selection.get("target_claim_limit_k"),
        "maximum_targeted_call_budget": selection.get("maximum_targeted_call_budget"),
        "random_seed": selection.get("random_seed"),
        "higher_cost_reference": bool(selection.get("higher_cost_reference")),
    }


def _paired_target_bootstrap(per_image: Mapping[str, Mapping[str, Optional[float]]],
                             strategy_a: str, strategy_b: str, metric: str,
                             *, iterations: int = 2000, seed: int = 17,
                             allowed_images: Optional[set[str]] = None) -> Dict[str, Any]:
    images = sorted(img for img, rows in per_image.items()
                    if strategy_a in rows and strategy_b in rows and
                    rows[strategy_a].get(metric) is not None and rows[strategy_b].get(metric) is not None and
                    (allowed_images is None or img in allowed_images))
    if not images or iterations <= 0:
        return {"strategy_a": strategy_a, "strategy_b": strategy_b, "metric": metric,
                "images": 0, "mean_difference": None, "ci_95": None}
    differences = [float(per_image[img][strategy_a][metric]) - float(per_image[img][strategy_b][metric])
                   for img in images]
    rng = random.Random(seed)
    samples = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                     for _ in range(iterations))
    return {"strategy_a": strategy_a, "strategy_b": strategy_b, "metric": metric,
            "images": len(images), "mean_difference": sum(differences) / len(differences),
            "ci_95": [samples[int(.025 * iterations)], samples[min(iterations - 1, int(.975 * iterations))]],
            "bootstrap_iterations": iterations, "seed": seed}


def _paired_sign_flip_test(differences: Sequence[float], *, permutations: int = 100_000,
                           seed: int = 271828, alpha: float = 0.05) -> Dict[str, Any]:
    """Deterministic two-sided image-level sign-flip test from analysis plan v1.0.0."""
    values=[float(value) for value in differences]
    if not values:
        return {"method":"two-sided paired sign-flip permutation", "images":0,
                "observed_mean_difference":None,"p_value":None,"permutations":permutations,"seed":seed,"alpha":alpha}
    observed=sum(values)/len(values)
    threshold=abs(observed)
    rng=random.Random(seed)
    extreme=0
    for _ in range(permutations):
        permuted=sum(value * (1 if rng.getrandbits(1) else -1) for value in values)/len(values)
        extreme += abs(permuted) >= threshold - 1e-15
    return {"method":"two-sided paired sign-flip permutation", "images":len(values),
        "observed_mean_difference":observed,"p_value":(extreme+1)/(permutations+1),
        "extreme_permutations":extreme,"permutations":permutations,"seed":seed,"alpha":alpha,
        "p_value_formula":"(extreme_permutations + 1) / (permutations + 1)"}


def score_target_selection(annotations: Sequence[Mapping[str, Any]],
                           predictions: Sequence[Mapping[str, Any]],
                           *, bootstrap_iterations: int = 2000, bootstrap_seed: int = 17,
                           require_protocol_provenance: bool = False) -> Dict[str, Any]:
    """Score E/F/G/H target ranking against final human labels, separately from caption decisions."""
    if require_protocol_provenance:
        _validate_prospective_analysis_settings(bootstrap_iterations,bootstrap_seed)
    annotations = _normalise_annotations(annotations)
    labels = {}
    for row in annotations:
        key = (str(row["image_id"]), str(row["claim_id"]))
        if key in labels:
            raise ValueError(f"duplicate final annotation for image/claim {key!r}; collapse annotator rows via the CSV loader first")
        labels[key] = row
    by_image_strategy = {}
    pair_validity = {}
    for row in predictions:
        condition = str(row.get("condition"))
        if condition not in {"E", "F", "G", "H"}:
            continue
        image_id = str(row["image_id"])
        selection = row.get("target_selection") or {}
        if not selection:
            continue
        by_image_strategy.setdefault(image_id, {})[condition] = _target_metrics_for_image(image_id, row, labels)
        if condition in {"E", "F", "G"}:
            if require_protocol_provenance:
                missing = [field for field in PROVENANCE_FIELDS if not str(row.get(field) or "").strip()]
                if missing:
                    raise ValueError(f"prospective E/F/G record missing protocol/template provenance for {image_id}/{condition}: {missing}")
                k=selection.get("target_claim_limit_k")
                selected=selection.get("selected_claims") or []
                if type(k) is not int or k < 1 or len(selected)!=k:
                    raise ValueError(f"prospective E/F/G record must select exactly its positive frozen K for {image_id}/{condition}")
            pair_validity.setdefault(image_id, {})[condition] = bool(selection.get("efg_paired_pool_valid"))
    paired_images = set()
    mismatch_ids = []
    legacy_unversioned_ids = []
    protocol_mismatch_ids = []
    rows_by_image = {}
    for row in predictions:
        if row.get("condition") in {"E", "F", "G"} and row.get("target_selection"):
            rows_by_image.setdefault(str(row["image_id"]), {})[str(row["condition"])] = row
    provenance_fields = (PROVENANCE_FIELDS if require_protocol_provenance else (
        "annotation_protocol_id", "annotation_protocol_version", "annotation_protocol_sha256",
        "annotation_template_version", "annotation_template_sha256"))
    for image_id, rows in rows_by_image.items():
        if set(rows) == {"E", "F", "G"}:
            signatures = {(r.get("image_sha256"), r["target_selection"].get("caption_bank_sha256"),
                           r["target_selection"].get("eligible_pool_sha256"),
                           r["target_selection"].get("eligible_claims_content_sha256"),
                           r["target_selection"].get("target_claim_limit_k"),
                           r["target_selection"].get("maximum_targeted_call_budget"),
                           r["target_selection"].get("base_call_budget"),
                           r["target_selection"].get("tavci_candidate_extra_call_budget"),
                           r["target_selection"].get("enhancement_extra_call_budget"),
                           r["target_selection"].get("original_evidence_context_sha256"),
                           r.get("run_hash"), r.get("run_uuid")) for r in rows.values()}
            provenance = {condition: {key: str(row.get(key) or "").strip()
                                      for key in provenance_fields}
                          for condition, row in rows.items()}
            complete_provenance = all(all(values.values()) for values in provenance.values())
            same_provenance = complete_provenance and len({tuple(values[k] for k in provenance_fields)
                                                           for values in provenance.values()}) == 1
            if not complete_provenance:
                legacy_unversioned_ids.append(image_id)
                if require_protocol_provenance:
                    raise ValueError(f"prospective E/F/G comparison lacks protocol/template provenance for image {image_id!r}")
            elif not same_provenance:
                protocol_mismatch_ids.append(image_id)
            has_identity_hashes = all(
                bool(r.get("image_sha256"))
                and bool(r["target_selection"].get("caption_bank_sha256"))
                and bool(r["target_selection"].get("eligible_pool_sha256"))
                and bool(r["target_selection"].get("eligible_claims_content_sha256"))
                and bool(r["target_selection"].get("original_evidence_context_sha256"))
                for r in rows.values())
            valid_pair_flags = all(pair_validity.get(image_id, {}).get(c) for c in "EFG")
            if len(signatures) == 1 and has_identity_hashes and same_provenance and valid_pair_flags:
                paired_images.add(image_id)
            else:
                mismatch_ids.append(image_id)
    comparisons = {}
    for baseline in ("F", "G"):
        comparisons[f"E_vs_{baseline}"] = {
            metric: _paired_target_bootstrap(by_image_strategy, "E", baseline, metric,
                iterations=bootstrap_iterations, seed=bootstrap_seed, allowed_images=paired_images)
            for metric in ("unsupported_claim_yield_at_k", "supported_new_detail_yield_at_k", "target_coverage_at_k")}
        comparisons[f"E_vs_{baseline}"]["valid_paired_image_count"] = len(paired_images)
        comparisons[f"E_vs_{baseline}"]["excluded_caption_or_pool_mismatch_image_ids"] = mismatch_ids
        comparisons[f"E_vs_{baseline}"]["legacy_unversioned_image_ids"] = legacy_unversioned_ids
        comparisons[f"E_vs_{baseline}"]["protocol_or_template_mismatch_image_ids"] = protocol_mismatch_ids
        if baseline=="F":
            paired_differences=[]
            for image_id in sorted(paired_images):
                e_value=by_image_strategy.get(image_id,{}).get("E",{}).get("unsupported_claim_yield_at_k")
                f_value=by_image_strategy.get(image_id,{}).get("F",{}).get("unsupported_claim_yield_at_k")
                if e_value is not None and f_value is not None:
                    paired_differences.append(float(e_value)-float(f_value))
            comparisons["E_vs_F"]["primary_sign_flip_test"]=_paired_sign_flip_test(paired_differences)
    means = {}
    for strategy in ("E", "F", "G", "H"):
        rows = [metrics[strategy] for metrics in by_image_strategy.values() if strategy in metrics]
        means[strategy] = {key: (sum(float(row[key]) for row in rows if row.get(key) is not None) /
                                 sum(row.get(key) is not None for row in rows) if any(row.get(key) is not None for row in rows) else None)
                           for key in ("unsupported_claim_yield_at_k", "supported_new_detail_yield_at_k", "target_coverage_at_k",
                                       "human_determinability_rate", "inspection_completion_rate", "inspection_resolution_rate",
                                       "actual_targeted_calls", "actual_targeted_latency_ms")}
        means[strategy]["images"] = len(rows)
    return {"by_strategy": means, "per_image": by_image_strategy, "paired_comparisons": comparisons,
            "target_annotation_coverage": {image_id: {strategy: {"selected": metrics["selected_claim_count"],
                "annotated": metrics["selected_annotated_count"],
                "determinate": metrics["selected_determinate_count"],
                "primary_score_status": metrics["primary_score_status"],
                "unscored_claim_ids": metrics["unscored_target_claim_ids"]}
                for strategy, metrics in strategies.items()} for image_id, strategies in by_image_strategy.items()},
            "human_labels_only": True,
            "metric_definitions": {"unsupported_claim_yield_at_k": "human-labeled contradicted/unsupported selected targets divided by all selected slots N_i; ambiguous and not-assessable remain in the denominator; missing/unresolved labels make the image-selector score incomplete",
                "unsupported_claim_yield_at_k_determinate_only": "sensitivity analysis: unsupported labels divided by determinate selected targets, only when every selected slot has a final label",
                "supported_new_detail_yield_at_k": "supported selected targets absent from original global caption divided by all selected slots N_i; importance filtering must follow the frozen predeclared threshold",
                "target_coverage_at_k": "determinate eligible unsupported assertions selected divided by all determinate eligible unsupported assertions, only when the full eligible pool is annotated",
                "inspection_completion_rate": "completed inspections divided by selected targets",
                "inspection_resolution_rate": "independently verified binary outcomes divided by selected targets; completion alone is not resolution"}}


def score_conditions(annotations: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]],
                    *, bootstrap_iterations: int = 2000, bootstrap_seed: int = 17,
                    require_protocol_provenance: bool = False) -> Dict[str, Any]:
    if require_protocol_provenance:
        _validate_prospective_analysis_settings(bootstrap_iterations,bootstrap_seed)
    annotations = _normalise_annotations(annotations)
    validate_records(annotations, predictions, require_protocol_provenance=require_protocol_provenance)
    labels = {(r["image_id"], r["claim_id"]): r for r in annotations}
    grouped: dict[str, list[tuple[str, Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
    image_condition: dict[tuple[str, str], tuple[int, int]] = {}
    pred_by_pair = {}
    for row in predictions:
        pred_by_pair[(row["image_id"], row["condition"])] = row
    # A human-annotated fact omitted from a caption is a false negative. For each
    # evaluated image/condition, materialize missing claims as unmentioned abstentions.
    for (image_id, condition), prediction_row in pred_by_pair.items():
        by_claim = {p["claim_id"]: p for p in prediction_row.get("claims", [])}
        for (ann_image, claim_id), ann in labels.items():
            if ann_image != image_id:
                continue
            pred = dict(by_claim.get(claim_id, {"claim_id": claim_id, "decision": "abstain", "mentioned": False}))
            pred.setdefault("mentioned", True)
            grouped[condition].append((image_id, ann, pred))
            if ann["truth"] not in DETERMINATE_TRUTH:
                continue
            positives, correct = image_condition.get((image_id, condition), (0, 0))
            is_positive = ann["truth"] == "supported"
            accepted = pred["decision"] in {"retain", "generalize"}
            image_condition[(image_id, condition)] = (positives + int(is_positive),
                                                       correct + int(is_positive and accepted))
    output = {c: _metrics_for(grouped.get(c, [])) for c in CONDITIONS}
    annotated_images = {r["image_id"] for r in annotations}
    condition_images = {c: {r["image_id"] for r in predictions if r["condition"] == c} for c in CONDITIONS}
    coverage = {c: {"annotated_images": len(annotated_images), "condition_images": len(condition_images[c]),
                    "coverage": len(condition_images[c]) / len(annotated_images) if annotated_images else None,
                    "complete": condition_images[c] == annotated_images,
                    "missing_image_ids": sorted(annotated_images - condition_images[c])}
                for c in CONDITIONS}
    telemetry = {}
    for condition in CONDITIONS:
        rows = [r.get("metrics", {}) for r in predictions if r.get("condition") == condition]
        def mean_known(key):
            vals = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
            return sum(vals) / len(vals) if vals else None
        telemetry[condition] = {"inference_latency_ms_mean": mean_known("inference_latency_ms"),
                                "pipeline_latency_ms_mean": mean_known("pipeline_latency_ms"),
                                "model_calls_mean": mean_known("model_calls"),
                                "targeted_inspections_mean": mean_known("targeted_inspections"),
                                "regions_inspected_mean": mean_known("regions_inspected"),
                                "peak_system_ram_gb_max": max((float(row["peak_system_ram_gb"]) for row in rows if isinstance(row.get("peak_system_ram_gb"), (int, float))), default=None),
                                "per_process_gpu_memory_gb_max": max((float(row["per_process_gpu_memory_gb"]) for row in rows if isinstance(row.get("per_process_gpu_memory_gb"), (int, float))), default=None)}
    means = {}
    per_image_recall = {}
    for condition in CONDITIONS:
        per_image = {}
        for (img, cond), (positive_count, correct_count) in image_condition.items():
            if cond == condition:
                per_image[img] = correct_count / positive_count if positive_count else None
        per_image_recall[condition] = per_image
        defined = [value for value in per_image.values() if value is not None]
        means[condition] = sum(defined) / len(defined) if defined else None
    return {"conditions": output, "condition_coverage": coverage, "telemetry": telemetry,
            "target_selection": score_target_selection(annotations, predictions,
                bootstrap_iterations=bootstrap_iterations, bootstrap_seed=bootstrap_seed,
                require_protocol_provenance=require_protocol_provenance),
            "per_image_supported_claim_recall": means, "per_image_recall": per_image_recall,
            "annotation_count": len(annotations), "image_count": len({r["image_id"] for r in annotations}),
            "paired_comparisons": {"E_vs_A": paired_bootstrap(image_condition, "E", "A"),
                                   "E_vs_D": paired_bootstrap(image_condition, "E", "D")}}


def paired_bootstrap(image_condition: Mapping[tuple[str, str], Sequence[tuple[int, int]]],
                     condition_a: str, condition_b: str, *, iterations: int = 2000, seed: int = 17) -> Dict[str, Any]:
    """Paired image bootstrap on per-image correct supported-claim recall difference."""
    def recall(values):
        # Current representation is (number of supported labels, number retained).
        # Accept the historical per-claim tuple sequence too for external callers.
        if isinstance(values, tuple) and len(values) == 2 and all(isinstance(x, (int, float)) for x in values):
            positives, correct = values
        else:
            positives = sum(int(bool(pos)) for pos, _ in values)
            correct = sum(int(bool(pos) and bool(hit)) for pos, hit in values)
        return correct / positives if positives else None
    paired_images = sorted({img for img, cond in image_condition if cond in {condition_a, condition_b}
                            and (img, condition_a) in image_condition and (img, condition_b) in image_condition})
    images = [img for img in paired_images
              if recall(image_condition[(img, condition_a)]) is not None
              and recall(image_condition[(img, condition_b)]) is not None]
    excluded_zero = len(paired_images) - len(images)
    if not images or iterations <= 0:
        return {"images": 0, "mean_difference": None, "ci_95": None,
                "excluded_zero_positive_pairs": excluded_zero}
    differences = [recall(image_condition[(img, condition_a)]) - recall(image_condition[(img, condition_b)]) for img in images]
    rng = random.Random(seed)
    samples = [sum(rng.choices(differences, k=len(differences))) / len(differences) for _ in range(iterations)]
    samples.sort()
    return {"images": len(images), "mean_difference": sum(differences) / len(differences),
            "ci_95": [samples[int(.025 * iterations)], samples[min(iterations - 1, int(.975 * iterations))]],
            "bootstrap_iterations": iterations, "seed": seed, "excluded_zero_positive_pairs": excluded_zero}
