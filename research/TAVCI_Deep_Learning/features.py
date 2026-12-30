"""Versioned pre-inspection features for the Claim Reliability Network."""
from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np


FEATURE_SCHEMA = "tavci-crn-features-v2"
CLAIM_TYPES = ("object", "attribute", "count", "relation", "text", "action", "other")
DEGRADATION_TYPES = ("clean", "noisy", "low_light", "blurred", "low_contrast", "unknown")
FEATURE_NAMES = (
    "occurrence_fraction", "support_fraction", "appearance_count_norm",
    "disappearance_count_norm", "trajectory_conflict", "original_caption_agreement",
    "detector_confidence_max", "detector_confidence_mean", "detector_missing", "detector_no_subject_match",
    "clip_support_strength", "clip_missing", "ocr_consistency", "ocr_missing",
    "degradation_severity", "degradation_missing",
    *(f"degradation_{name}" for name in DEGRADATION_TYPES),
    *(f"claim_{name}" for name in CLAIM_TYPES),
)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _claim_id(claim: Any) -> str:
    return str(_get(claim, "assertion_key", "") or "")


def _match_score(matcher: Any, query: str, label: str) -> float:
    if not query or not label:
        return 0.0
    try:
        return float(matcher.agreement(query, label)) if matcher is not None else float(query.casefold() == label.casefold())
    except Exception:
        return float(query.casefold() == label.casefold())


def build_crn_features(*, claim: Any, trajectory: Any, all_views: Sequence[str],
                       original_claims: Sequence[Any], original_verdict: Any,
                       detections: Sequence[Any], matcher: Any,
                       detector_available: bool | None = None,
                       degradation_type: str | None = None, degradation_severity: float = 0.0,
                       ocr_text: str | None = None) -> dict[str, float]:
    """Build a fixed feature vector using only information available before target inspection.

    A missing detector/CLIP/OCR observation has its own indicator and a zero value;
    zero is therefore never interpreted as observed negative evidence by itself.
    """
    claim_key = _claim_id(claim)
    occurrences = list(_get(trajectory, "occurrences", ()) or ())
    views = tuple(dict.fromkeys(str(v) for v in all_views)) or ("original",)
    exact_by_view: dict[str, bool] = {}
    for occurrence in occurrences:
        occurrence_claim = _get(occurrence, "claim")
        exact_by_view[str(_get(occurrence, "view", ""))] = (
            exact_by_view.get(str(_get(occurrence, "view", "")), False)
            or _claim_id(occurrence_claim) == claim_key)
    occurrence_n = sum(exact_by_view.values())
    view_n = max(1, len(views))
    original_present = any(_claim_id(item) == claim_key for item in original_claims)
    present_transformed = sum(exact_by_view.get(view, False) for view in views if view != "original")
    transformed_n = max(1, sum(view != "original" for view in views))
    state = str(_get(trajectory, "state", "unresolved"))

    matched_confidences: list[float] = []
    subject = str(_get(claim, "subject", "") or "")
    for detection in detections:
        label = str(_get(detection, "label", "") or "")
        if _match_score(matcher, subject, label) >= 0.8:
            try:
                matched_confidences.append(max(0.0, min(1.0, float(_get(detection, "confidence", 0.0)))))
            except (TypeError, ValueError):
                matched_confidences.append(0.0)
    detector_missing = detector_available is not True
    # No subject match is distinct from detector unavailability. The CRN receives
    # zero confidence plus this missing flag only when there is no detector result.
    verdict_evidence = list(_get(original_verdict, "evidence", ()) or ()) if original_verdict else []
    clip_items = [e for e in verdict_evidence if str(_get(e, "kind", "")) == "clip"]
    clip_missing = not bool(clip_items)
    clip_support = max((float(_get(e, "strength", 0.0)) * int(_get(e, "direction", 0))
                        for e in clip_items), default=0.0)
    claim_type = str(_get(claim, "kind", "other")).casefold()
    claim_type = claim_type if claim_type in CLAIM_TYPES else "other"
    text_claim = claim_type == "text"
    ocr_missing = text_claim and ocr_text is None
    text_value = str(_get(claim, "value", "") or _get(claim, "text", "") or "").strip().casefold()
    ocr_consistency = (float(bool(text_value and text_value in (ocr_text or "").casefold()))
                       if text_claim and ocr_text is not None else 0.0)
    degradation_missing = degradation_type is None or degradation_type not in DEGRADATION_TYPES[:-1]
    degradation_type = "unknown" if degradation_missing else degradation_type

    features = {name: 0.0 for name in FEATURE_NAMES}
    features.update({
        "occurrence_fraction": occurrence_n / view_n,
        "support_fraction": present_transformed / transformed_n,
        "appearance_count_norm": min(1.0, present_transformed / transformed_n),
        "disappearance_count_norm": max(0.0, 1.0 - present_transformed / transformed_n) if original_present else 0.0,
        "trajectory_conflict": float(state == "conflicting"),
        "original_caption_agreement": float(original_present),
        "detector_confidence_max": max(matched_confidences, default=0.0),
        "detector_confidence_mean": float(np.mean(matched_confidences)) if matched_confidences else 0.0,
        "detector_missing": float(detector_missing),
        "detector_no_subject_match": float(detector_available is True and not matched_confidences),
        "clip_support_strength": max(-1.0, min(1.0, clip_support)),
        "clip_missing": float(clip_missing),
        "ocr_consistency": ocr_consistency,
        "ocr_missing": float(ocr_missing),
        "degradation_severity": max(0.0, min(1.0, float(degradation_severity))),
        "degradation_missing": float(degradation_missing),
        f"degradation_{degradation_type}": 1.0,
        f"claim_{claim_type}": 1.0,
    })
    return features


def features_to_array(features: Mapping[str, Any]) -> np.ndarray:
    missing = [name for name in FEATURE_NAMES if name not in features]
    extra = set(features) - set(FEATURE_NAMES)
    if missing or extra:
        raise ValueError(f"CRN feature schema mismatch; missing={missing}, extra={sorted(extra)}")
    values = np.asarray([features[name] for name in FEATURE_NAMES], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("CRN features must be finite")
    return values
