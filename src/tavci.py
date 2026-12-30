"""Claim-level TAVCI trajectory alignment, targeted inspection and reporting.

Semantic grouping is intentionally separate from exact assertion identity. Group
state never changes an individual claim verdict. Transformation-derived captions
select what to reinspect; only evidence collected on the untouched original can
change a claim's verification outcome.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import itertools
import platform
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
from PIL import Image

from .claim_verifier import usable_claims
from .text_matching import TextMatcher, lemma
from .vision_types import Claim, ClaimVerdict, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED


DEFAULT_TRANSFORMATIONS = ("denoised", "sharpened", "brightness_contrast", "gamma")
SELECTOR_ALGORITHM_ID = "tavci-claim-priority"
SELECTOR_ALGORITHM_VERSION = "1.0.0"
DEFAULT_SELECTOR_WEIGHTS = {
    "cross_view_conflict": 5, "transformation_only_appearance": 4,
    "disappearance": 3, "original_uncertainty": 2,
    "claim_importance": 2, "inspectability": 1, "original_localization": 1,
}
DEFAULT_UNCERTAINTY_WEIGHTS = {
    "original_uncertainty": 3, "claim_importance": 2,
    "inspectability": 1, "original_localization": 1,
}
_COLORS = {"red", "orange", "yellow", "green", "blue", "cyan", "purple", "pink", "brown", "white", "gray", "grey",
           "black", "silver", "gold", "golden", "beige", "teal", "turquoise", "navy", "crimson", "violet", "magenta"}
_SHAPES = {"round", "square", "rectangular", "triangular", "oval", "circular", "long", "short", "wide", "narrow"}
_SIZES = {"small", "large", "big", "tiny", "huge", "tall", "short", "wide", "narrow"}
_MATERIALS = {"wooden", "metal", "metallic", "plastic", "glass", "paper", "stone", "fabric", "leather"}
_OPPOSITE_ACTIONS = {
    "posture": {"sit", "stand", "lie", "kneel"},
    "vertical_motion": {"rise", "fall", "ascend", "descend"},
    "open_state": {"open", "close"},
    "possession": {"hold", "drop", "release"},
    "entry": {"enter", "exit", "leave"},
}
_DIRECTIONAL_RELATIONS = {
    "horizontal_position": {"left of", "right of"},
    "vertical_position": {"above", "below", "under", "over", "on", "on top of"},
    "depth_position": {"behind", "in front of"},
    "adjacency": {"next to", "beside", "near", "close to"},
    "containment": {"inside", "within", "outside"},
}


def _norm(value: str) -> str:
    return " ".join(value.casefold().replace("-", " ").split())


def infer_property(claim: Claim) -> str:
    if claim.property_name:
        return _norm(claim.property_name)
    val = _norm(claim.value)
    if claim.kind == "attribute":
        if val in _COLORS:
            return "color"
        if val in _SHAPES:
            return "shape"
        if val in _SIZES:
            return "size"
        if val in _MATERIALS:
            return "material"
        return "attribute"
    if claim.kind == "action":
        for name, verbs in _OPPOSITE_ACTIONS.items():
            if lemma(val) in verbs or val in verbs:
                return f"action:{name}"
        return f"action:{val}"
    if claim.kind == "relation":
        for name, relations in _DIRECTIONAL_RELATIONS.items():
            if val in relations:
                return f"relation:{name}"
        return f"relation:{val}"
    return claim.kind


def transformation_provenance(key: str, result: Any, original_size: Tuple[int, int],
                              source_image_hash: str = "") -> Dict[str, Any]:
    """Serialize transformation parameters and reproducibility metadata."""
    image = result.pil
    info_loss = {
        "denoised": "possible fine-detail loss",
        "sharpened": "possible noise amplification or edge artifacts",
        "brightness_contrast": "possible highlight or shadow clipping",
        "gamma": "possible highlight or shadow clipping",
    }.get(key, "unknown; inspect operation parameters")
    return {
        "id": key, "type": result.method, "parameters": dict(result.params),
        "dimensions": {"width": image.width, "height": image.height},
        "original_dimensions": {"width": original_size[0], "height": original_size[1]},
        "source_image_sha256": source_image_hash,
        "coordinate_mapping": "identity: classical pointwise/local filters preserve pixel coordinates",
        "information_loss_risk": info_loss,
        "sequence": [{"type": result.method, "parameters": dict(result.params)}],
        "processing_ms": round(float(result.time_ms), 3),
        "method": "OpenCV classical transformation", "opencv_version": cv2.__version__,
    }


def same_semantic_slot(a: Claim, b: Claim, matcher: Optional[TextMatcher] = None) -> bool:
    """Whether two occurrences express a property slot about the same entity.

    This does not compare asserted values and must never be used to look up a verdict.
    Explicit entity IDs allow unlike object labels to be aligned as identity conflicts.
    Without an ID, object claims align only when their labels are equivalent/general-
    specific matches recognized by TextMatcher.
    """
    matcher = matcher or TextMatcher()
    if a.kind != b.kind:
        return False
    if a.entity_id and b.entity_id and a.entity_id != b.entity_id:
        return False
    same_explicit_entity = bool(a.entity_id and b.entity_id and a.entity_id == b.entity_id)
    if not same_explicit_entity and a.subject and b.subject:
        if matcher.agreement(a.subject, b.subject) < 0.8:
            return False
    elif not same_explicit_entity and a.subject != b.subject:
        return False
    if a.kind == "object":
        if a.entity_id and b.entity_id:
            return True
        return matcher.agreement(a.value or a.subject, b.value or b.subject) >= 0.8
    if a.kind == "relation":
        if matcher.agreement(a.object, b.object) < 0.8:
            return False
    return infer_property(a) == infer_property(b)


def values_conflict(a: Claim, b: Claim, matcher: Optional[TextMatcher] = None) -> bool:
    """Whether same-slot occurrences assert incompatible values or polarity."""
    matcher = matcher or TextMatcher()
    if a.polarity != b.polarity:
        return True
    if a.assertion_key == b.assertion_key:
        return False
    av, bv = _norm(a.value), _norm(b.value)
    if a.kind == "action":
        if matcher.agreement(av, bv) >= 0.8:
            return False
        family = infer_property(a)
        return family != infer_property(b) or (av != bv and family in {"action:posture", "action:vertical_motion",
                                                                         "action:open_state", "action:possession", "action:entry"})
    if a.kind == "relation":
        return av != bv and matcher.agreement(av, bv) < 0.8
    return matcher.agreement(av, bv) < 0.8


@dataclass
class ClaimOccurrence:
    claim: Claim
    verdict: Optional[ClaimVerdict]
    view: str
    group_id: str
    targeted: bool = False
    targeting: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        v = self.verdict
        disposition = {
            SUPPORTED: "retain", PARTIAL: "retain_with_lower_specificity",
            UNSUPPORTED: "reject", UNCERTAIN: "abstain",
        }.get(v.status, "require_further_inspection") if v else "require_further_inspection"
        return {
            "record_id": self.claim.record_id, "claim_id": self.claim.id,
            "assertion_key": self.claim.assertion_key,
            "canonical_representation": self.claim.canonical_representation,
            "claim": self.claim.text, "kind": self.claim.kind, "subject": self.claim.subject,
            "property": infer_property(self.claim), "value": self.claim.value, "object": self.claim.object,
            "polarity": self.claim.polarity, "qualifiers": list(self.claim.qualifiers),
            "entity_id": self.claim.entity_id, "view": self.view,
            "view_id": self.claim.view_id or f"{self.view}:global",
            "source_caption": self.claim.source_caption, "source_model": self.claim.source_model,
            "source_type": self.claim.source_type, "source_image_hash": self.claim.source_image_hash,
            "crop_coordinates": self.claim.crop_coordinates,
            "transformation_id": self.claim.transformation_id,
            "transformation_provenance": self.claim.transformation_provenance,
            "semantic_group_id": self.group_id, "targeted_inspection": self.targeted,
            "targeting": self.targeting,
            "verification": v.to_dict() if v else None,
            "individual_verdict": v.status if v else "not_inspected",
            "verified": bool(v and v.verified),
            "final_disposition": disposition,
            "confidence": None,  # no calibrated probability is produced here
        }


@dataclass
class ClaimTrajectory:
    group_id: str
    semantic_slot: Dict[str, str]
    occurrences: List[ClaimOccurrence]
    state: str
    conflict_pairs: List[Tuple[str, str]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        views = sorted({o.view for o in self.occurrences})
        assertions = []
        for o in self.occurrences:
            if o.claim.assertion_key not in assertions:
                assertions.append(o.claim.assertion_key)
        return {"group_id": self.group_id, "semantic_slot": self.semantic_slot,
                "trajectory_state": self.state, "views": views, "assertion_keys": assertions,
                "conflict_pairs": [list(x) for x in self.conflict_pairs],
                "occurrence_ids": [o.claim.record_id for o in self.occurrences]}


def _trajectory_state(occurrences: Sequence[ClaimOccurrence], views: Sequence[str], matcher: TextMatcher) -> Tuple[str, List[Tuple[str, str]]]:
    conflicts: List[Tuple[str, str]] = []
    for a, b in itertools.combinations(occurrences, 2):
        if a.view != b.view and values_conflict(a.claim, b.claim, matcher):
            conflicts.append((a.claim.record_id, b.claim.record_id))
        elif a.view == b.view and values_conflict(a.claim, b.claim, matcher):
            conflicts.append((a.claim.record_id, b.claim.record_id))
    if conflicts:
        return "conflicting", conflicts
    original_present = any(o.view == "original" for o in occurrences)
    transformed_present = {o.view for o in occurrences if o.view != "original"}
    transformed_views = {v for v in views if v != "original"}
    assertion_keys = {o.claim.assertion_key for o in occurrences}
    if len(assertion_keys) == 1 and original_present and transformed_views <= transformed_present:
        return "stable", conflicts
    if original_present and transformed_views - transformed_present:
        return "disappearing", conflicts
    if not original_present and transformed_present:
        return "transformation_dependent", conflicts
    if original_present and transformed_present:
        return "disappearing", conflicts
    return "unresolved", conflicts


def align_claims(claims_by_view: Mapping[str, Sequence[Claim]], matcher: Optional[TextMatcher] = None
                 ) -> Tuple[List[ClaimTrajectory], List[ClaimOccurrence]]:
    """Align occurrences into semantic slots without merging their assertions/verdicts."""
    matcher = matcher or TextMatcher()
    groups: List[List[ClaimOccurrence]] = []
    seen_per_view: set[Tuple[str, str]] = set()
    for view, claims in claims_by_view.items():
        for claim in claims:
            claim.candidate = claim.candidate or view
            claim.source_caption = claim.source_caption or ""
            duplicate_key = (view, claim.assertion_key)
            if duplicate_key in seen_per_view:
                continue
            seen_per_view.add(duplicate_key)
            occ = ClaimOccurrence(claim=claim, verdict=None, view=view, group_id="")
            group = next((g for g in groups if same_semantic_slot(g[0].claim, claim, matcher)), None)
            if group is None:
                groups.append([occ])
            else:
                group.append(occ)
    trajectories: List[ClaimTrajectory] = []
    all_occurrences: List[ClaimOccurrence] = []
    for idx, occurrences in enumerate(groups, 1):
        group_id = f"g{idx:04d}"
        for occurrence in occurrences:
            occurrence.group_id = group_id
        rep = occurrences[0].claim
        slot = {"kind": rep.kind, "subject": rep.subject, "property": infer_property(rep),
                "object": rep.object, "entity_id": rep.entity_id}
        state, pairs = _trajectory_state(occurrences, list(claims_by_view), matcher)
        trajectories.append(ClaimTrajectory(group_id, slot, occurrences, state, pairs))
        all_occurrences.extend(occurrences)
    return trajectories, all_occurrences


def _exact_verdict(claim: Claim, verdicts: Sequence[ClaimVerdict]) -> Optional[ClaimVerdict]:
    """Return a verdict only for the same exact assertion, never a semantic sibling."""
    matches = [v for v in verdicts if v.claim.assertion_key == claim.assertion_key]
    return matches[0] if len(matches) == 1 else None


def rank_targeted_claims(trajectories: Sequence[ClaimTrajectory], original_verdicts: Sequence[ClaimVerdict],
                         limit: int, detections: Sequence[Any] = (), matcher: Optional[TextMatcher] = None,
                         original_claims: Sequence[Claim] = (), *, strategy: str = "tavci",
                         weights: Optional[Mapping[str, float]] = None, random_seed: Optional[int] = None
                         ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return a strategy-ranked unique assertion pool and its selected prefix.

    ``tavci`` uses trajectory instability plus original-image metadata. ``uncertainty_only``
    uses original verdict uncertainty and non-transform metadata only. ``random`` shuffles
    the same pool from a recorded seed. ``all_eligible`` provides a stable high-cost reference.
    Scores are priority heuristics, never probabilities.
    """
    if strategy not in {"tavci", "uncertainty_only", "random", "all_eligible"}:
        raise ValueError("unknown target selector strategy: " + str(strategy))
    matcher = matcher or TextMatcher()
    chosen_weights = dict(DEFAULT_SELECTOR_WEIGHTS if strategy == "tavci" else DEFAULT_UNCERTAINTY_WEIGHTS)
    if weights:
        unknown = set(weights) - set(chosen_weights)
        if unknown:
            raise ValueError(f"weights contain unsupported components for {strategy}: {sorted(unknown)}")
        chosen_weights.update({key: float(value) for key, value in weights.items()})
    original_by_key = {v.claim.assertion_key: v for v in original_verdicts}
    ranked: Dict[str, Dict[str, Any]] = {}
    original_keys = {c.assertion_key for c in original_claims}
    for trajectory in trajectories:
        for occurrence in trajectory.occurrences:
            claim = occurrence.claim
            if occurrence.view == "original":
                continue
            prior = original_by_key.get(claim.assertion_key)
            if prior is None and claim.assertion_key in original_keys:
                # The exact assertion was already present in the original caption and
                # will receive its original-image verification in the baseline pass.
                continue
            if prior is not None and prior.status in {SUPPORTED, PARTIAL} and prior.verified:
                continue
            features: Dict[str, float] = {}
            reasons: List[str] = []
            if strategy == "tavci":
                if trajectory.state == "conflicting":
                    features["cross_view_conflict"] = 1
                    reasons.append("assertions in this semantic slot conflict across views")
                elif trajectory.state == "transformation_dependent":
                    features["transformation_only_appearance"] = 1
                    reasons.append("assertion appears only in transformed view(s)")
                elif trajectory.state == "disappearing":
                    features["disappearance"] = 1
                    reasons.append("assertion is absent from some configured views")
            if prior is None or not prior.verified or prior.status in {UNCERTAIN, PARTIAL}:
                features["original_uncertainty"] = 1
                reasons.append("no conclusive exact-claim verification is available")
            if claim.importance == "high":
                features["claim_importance"] = 1
                reasons.append("claim is marked high importance")
            if claim.kind in {"object", "attribute", "action", "relation", "count"}:
                features["inspectability"] = 1
            if any(matcher.agreement(claim.subject, d.label) >= 0.8 for d in detections if claim.subject):
                features["original_localization"] = 1
                reasons.append("an original-image detection can localize the subject")
            components = {key: round(features[key] * chosen_weights[key], 6)
                          for key in features if key in chosen_weights}
            score = float(sum(components.values()))
            key = claim.assertion_key
            candidate = {"claim": claim, "assertion_key": key, "view": occurrence.view,
                         "group_id": trajectory.group_id, "heuristic_priority": score,
                         "priority_components": components, "selection_reasons": reasons,
                         "estimated_cost": "low" if claim.kind in {"attribute", "text"} else "moderate",
                         "source_views": [], "trajectory_state": trajectory.state,
                         "original_verdict": prior.to_dict() if prior else None,
                         "absent_from_original_global_caption": key not in original_keys,
                         "selector_strategy": strategy, "random_seed": random_seed}
            current = ranked.get(key)
            if current is None:
                candidate["source_views"] = [occurrence.view]
                ranked[key] = candidate
            else:
                current["source_views"] = sorted(set(current["source_views"]) | {occurrence.view})
                if (candidate["heuristic_priority"], candidate["claim"].record_id) > (
                        current["heuristic_priority"], current["claim"].record_id):
                    candidate["source_views"] = current["source_views"]
                    ranked[key] = candidate
    pool = list(ranked.values())
    if strategy == "random":
        import random
        if random_seed is None:
            raise ValueError("random selector requires a reproducible random_seed")
        ordered = sorted(pool, key=lambda x: x["assertion_key"])
        random.Random(int(random_seed)).shuffle(ordered)
        for rank, item in enumerate(ordered, 1):
            item["heuristic_priority"] = float(len(ordered) - rank + 1)
            item["priority_components"] = {"seeded_random_rank": len(ordered) - rank + 1}
            item["rank"] = rank
    elif strategy == "all_eligible":
        ordered = sorted(pool, key=lambda x: x["claim"].record_id)
    else:
        ordered = sorted(pool, key=lambda x: (-x["heuristic_priority"], x["claim"].record_id))
    for rank, item in enumerate(ordered, 1):
        item["rank"] = rank
    return ordered[:max(0, limit)], ordered


def prioritize_targeted_claims(trajectories: Sequence[ClaimTrajectory], original_verdicts: Sequence[ClaimVerdict],
                               limit: int, detections: Sequence[Any] = (),
                               matcher: Optional[TextMatcher] = None,
                               original_claims: Sequence[Claim] = ()) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper for the frozen default TAVCI selector."""
    selected, _ = rank_targeted_claims(trajectories, original_verdicts, limit, detections, matcher, original_claims)
    return selected


def _state_disposition(verdict: Optional[ClaimVerdict]) -> str:
    if verdict is None or not verdict.verified:
        return "require_further_inspection"
    if verdict.status == SUPPORTED:
        return "retain"
    if verdict.status == PARTIAL:
        return "retain_with_lower_specificity"
    if verdict.status == UNSUPPORTED:
        return "reject"
    return "abstain"


def build_tavci_report(candidates: Mapping[str, Any], selected: str,
                       transformations: Mapping[str, Dict[str, Any]],
                       matcher: Optional[TextMatcher] = None,
                       simulated: bool = False,
                       targeted_selection: Sequence[Mapping[str, Any]] = (),
                       experiment_config: Optional[Dict[str, Any]] = None,
                       claim_extraction_debug: Sequence[Mapping[str, Any]] = (),
                       enabled: bool = True,
                       eligible_target_pool: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """Build separate assertion and semantic-group ledgers, including exact verdict evidence."""
    matcher = matcher or TextMatcher()
    claims_by_view = {key: outcome.claims for key, outcome in candidates.items() if outcome.caption}
    trajectories, occurrences = align_claims(claims_by_view, matcher)
    selected_by_view = {key: outcome.verdicts for key, outcome in candidates.items()}
    targeted_by_key = {str(item["assertion_key"]): item for item in targeted_selection}
    for occurrence in occurrences:
        occurrence.verdict = _exact_verdict(occurrence.claim, selected_by_view.get(occurrence.view, []))
        # A priority choice is not an inspection. Mark an occurrence targeted only
        # when an inspection actually completed; retain selection/skip metadata in
        # `targeting` so the audit can distinguish these states.
        item = targeted_by_key.get(occurrence.claim.assertion_key)
        if item is not None:
            occurrence.targeted = bool(item.get("inspection_completed", False))
            occurrence.targeting = {k: v for k, v in item.items() if k not in {"claim", "assertion_key", "verdict"}}
            if occurrence.verdict is None and item.get("verdict") is not None:
                occurrence.verdict = item["verdict"]
    group_rows = [t.to_dict() for t in trajectories]
    assertion_rows = [o.to_dict() for o in occurrences]
    chosen = candidates.get(selected)
    verdicts = list(chosen.verdicts) if chosen else []
    final_claims = [v.broadened_to or v.claim.text for v in verdicts
                    if v.status == SUPPORTED and v.verified]
    partial_claims = [v.broadened_to or v.claim.text for v in verdicts
                      if v.status == PARTIAL and v.verified]
    uncertain_claims = [v.claim.text for v in verdicts
                        if not v.verified or v.status == UNCERTAIN]
    unsupported_claims = [v.claim.text for v in verdicts if v.status == UNSUPPORTED and v.verified]
    omitted_or_unverified = [v.claim.text for v in verdicts
                             if v.claim.importance in {"high", "medium"} and
                             (not v.verified or v.status in {PARTIAL, UNCERTAIN})]
    target_rows = []
    for item in targeted_selection:
        claim = item["claim"]
        verdict = item.get("verdict")
        operation = item.get("inspection_operation") or {}
        target_rows.append({"assertion_key": item["assertion_key"], "claim_id": claim.record_id,
                            "claim": claim.text, "target_view": item["view"], "group_id": item["group_id"],
                            "source_view_ids": list(item.get("source_views", [item["view"]])),
                            "trajectory_state": item.get("trajectory_state", "unknown"),
                            "selector_strategy": item.get("selector_strategy", "tavci"),
                            "rank": item.get("rank"), "random_seed": item.get("random_seed"),
                            **({"legacy_tavci_priority": item.get("legacy_tavci_priority"),
                                "legacy_tavci_priority_components": item.get("legacy_tavci_priority_components", {})}
                               if "legacy_tavci_priority" in item else {}),
                            **({"preinspection_crn_features": item.get("preinspection_crn_features"),
                                "preinspection_feature_schema": item.get("preinspection_feature_schema")}
                               if "preinspection_crn_features" in item else {}),
                            **({"crn_error_probability": item.get("crn_error_probability"),
                                "crn_temperature": item.get("crn_temperature"),
                                "crn_feature_schema": item.get("crn_feature_schema"),
                                "deep_learning_features": item.get("deep_learning_features")}
                               if "crn_error_probability" in item else {}),
                            "absent_from_original_global_caption": bool(item.get("absent_from_original_global_caption", False)),
                            "heuristic_priority": item["heuristic_priority"],
                            "priority_components": item["priority_components"],
                            "selection_reasons": item["selection_reasons"], "estimated_cost": item["estimated_cost"],
                            "original_image_baseline_verdict": item.get("original_verdict"),
                            "inspected_image": "original" if item.get("inspection_completed") else None,
                            "inspection_status": item.get("inspection_status", "prioritized_not_attempted"),
                            "inspection_attempted": bool(item.get("inspection_attempted", False)),
                            "inspection_completed": bool(item.get("inspection_completed", False)),
                            "inspection_resolved": bool(item.get("inspection_resolved", False)),
                            "inspection_ran": bool(item.get("inspection_ran", False)),
                            "calls_used": int(item.get("calls_used", 0)),
                            "inspection_note": item.get("inspection_note", "prioritized only; inspection was not attempted"),
                            "inspection_latency_ms": float(item.get("inspection_latency_ms", 0.0)),
                            "inspection_operation": operation,
                            "condition_id": item.get("condition_id"),
                            "image_sha256": item.get("image_sha256"),
                            "original_image_identity": item.get("original_image_identity"),
                            "original_image_identity_schema": operation.get("original_image_identity_schema"),
                            "original_image_identity_sha256": operation.get("original_image_identity_sha256"),
                            "image_width": operation.get("image_width"),
                            "image_height": operation.get("image_height"),
                            "image_color_representation": operation.get("image_color_representation"),
                            "original_image_context_id": operation.get("original_image_context_id"),
                            "run_uuid": item.get("run_uuid"),
                            "dependency_schema_version": item.get("dependency_schema_version"),
                            "subject_dependency": item.get("subject_dependency"),
                            "object_dependency": item.get("object_dependency"),
                            "machine_verdict": operation.get("machine_verdict"),
                            "visible_evidence": operation.get("visible_evidence"),
                            "explanation": operation.get("explanation"),
                            "limitations": operation.get("limitations"),
                            "region_xyxy": operation.get("region_xyxy"),
                            "response_sha256": operation.get("response_sha256"),
                            "model_id": operation.get("model_id"),
                            "model_family": operation.get("model_family"),
                            "provider": operation.get("provider"),
                            "verification_prompt_version": operation.get("verification_prompt_version"),
                            "verification_result": operation.get("verification_result"),
                            "inspection_error": (item.get("inspection_operation") or {}).get("error"),
                            "evidence_sources": ([e.family for e in verdict.evidence] if verdict else []),
                            "evidence_independence": ([{"family": e.family, "kind": e.kind,
                                                         "independent": bool(e.independent)}
                                                        for e in verdict.evidence] if verdict else []),
                            "final_inspection_result": verdict.to_dict() if verdict else None,
                            "verdict": verdict.to_dict() if verdict else None})
    pool_rows = [{"assertion_key": item["assertion_key"], "claim_id": item["claim"].record_id,
                  "claim": item["claim"].text, "kind": item["claim"].kind,
                  "source_view_ids": list(item.get("source_views", [])),
                  "semantic_group_id": item["group_id"], "trajectory_state": item.get("trajectory_state"),
                  "absent_from_original_global_caption": bool(item.get("absent_from_original_global_caption", False)),
                  "original_image_baseline_verdict": item.get("original_verdict"),
                  **({"legacy_tavci_priority": item.get("legacy_tavci_priority"),
                      "legacy_tavci_priority_components": item.get("legacy_tavci_priority_components", {})}
                     if "legacy_tavci_priority" in item else {}),
                  **({"preinspection_crn_features": item.get("preinspection_crn_features"),
                      "preinspection_feature_schema": item.get("preinspection_feature_schema")}
                     if "preinspection_crn_features" in item else {}),
                  **({"crn_error_probability": item.get("crn_error_probability"),
                      "crn_temperature": item.get("crn_temperature"),
                      "crn_feature_schema": item.get("crn_feature_schema"),
                      "deep_learning_features": item.get("deep_learning_features")}
                     if "crn_error_probability" in item else {}),
                  "claim_object": item["claim"]} for item in eligible_target_pool]
    return {
        "method": "TAVCI v0.2 targeted original-image inspection",
        "enabled": bool(enabled),
        "simulated": bool(simulated), "original_is_authoritative": True,
        "generator_dependency": "All transformation captions share the same primary generator and source image; view counts are not votes.",
        "transformations": dict(transformations), "claim_groups": group_rows,
        "claims": assertion_rows, "targeted_inspections": target_rows,
        "eligible_target_pool": [{k: v for k, v in row.items() if k != "claim_object"} for row in pool_rows],
        "claim_extraction_debug": list(claim_extraction_debug),
        "final_supported_claims": final_claims,
        "final_partial_claims": partial_claims,
        "final_uncertain_claims": uncertain_claims,
        "final_unsupported_claims": unsupported_claims,
        "omitted_or_unverified_details": omitted_or_unverified,
        "final_caption_basis": "selected candidate's raw caption is preserved as an explicitly unverified draft; evidence-grounded facts and per-claim outcomes are rendered separately from original-image evidence",
        "scores_are_probabilities": False,
        "experiment_config": experiment_config or {},
    }


def experiment_configuration(toolbox: Any, *, inference_mode: str, image_size: Tuple[int, int],
                             enable_tavci: bool, transformations: Mapping[str, Dict[str, Any]],
                             tavci_call_budget: int, target_limit: int, verification_config: Any,
                             preprocessing: str = "PIL RGB; global caption calls cap the longest side at 1024 pixels with LANCZOS; verifier evidence uses original coordinates",
                             base_call_budget: Optional[int] = None,
                             verify_claims: Optional[bool] = None,
                             enhancement_candidate_policy: Optional[str] = None,
                             enhancement_extra_call_budget: int = 0,
                             enhancement_candidate_keys: Sequence[str] = (),
                             tavci_view_keys: Sequence[str] = (),
                             tavci_candidate_call_budget: Optional[int] = None) -> Dict[str, Any]:
    """Snapshot effective, serializable settings for later paired experiment runs."""
    packages = {"python": platform.python_version(), "opencv": cv2.__version__}
    for package in ("numpy", "Pillow", "torch", "transformers", "bitsandbytes", "streamlit"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    models = toolbox.active_models()
    return {
        "schema_version": "tavci-experiment-config-0.4",
        "models": {role: {"identifier": item.get("model_id") or item.get("name"),
                          "version_or_revision": item.get("revision") or item.get("commit_hash") or "not recorded",
                          "loading": item} for role, item in models.items()},
        "prompt_configuration": {"global_prompt": "src.understanding_pipeline.GLOBAL_PROMPT",
                                 "temperature": 0.0, "max_tokens": 300},
        "inference_mode": inference_mode,
        "base_call_budget": base_call_budget,
        "verify_claims": verify_claims,
        "enhancement_candidate_policy": enhancement_candidate_policy,
        "enhancement_extra_call_budget": int(enhancement_extra_call_budget),
        "enhancement_candidate_keys": sorted(set(enhancement_candidate_keys)),
        "enable_tavci": bool(enable_tavci),
        "tavci_view_keys": list(tavci_view_keys) if enable_tavci else [],
        "transformations": dict(transformations),
        "tavci_extra_call_budget": int(tavci_call_budget if enable_tavci else 0),
        "targeted_inspection_call_budget": int(tavci_call_budget if enable_tavci else 0),
        "tavci_candidate_extra_call_budget": int((tavci_candidate_call_budget if tavci_candidate_call_budget is not None
                                                    else tavci_call_budget) if enable_tavci else 0),
        "targeted_claim_limit": int(target_limit if enable_tavci else 0),
        "verification_configuration": asdict(verification_config) if is_dataclass(verification_config) else {},
        "image": {"width": image_size[0], "height": image_size[1], "preprocessing": preprocessing},
        "random_seeds": {"python": None, "numpy": None, "torch": None,
                         "note": "deterministic classical transformations; generator decoding uses temperature 0"},
        "software_versions": packages,
        "evidence_interpretation": "heuristic support strengths are uncalibrated, not probabilities",
    }
