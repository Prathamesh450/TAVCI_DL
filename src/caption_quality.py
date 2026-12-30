"""Separate caption-quality diagnostics from image-fact evidence.

All automated values here are uncalibrated heuristics. They describe textual
properties and parser traces; they are not evidence that an assertion is true.
The final caption policy uses these diagnostics only as a provisional
comparison after factual eligibility, and never lets them override the evidence
gate or a human quality annotation.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence

from .vision_types import PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED, Claim, ClaimVerdict

CAPTION_QUALITY_POLICY_ID = "tavci-caption-quality-diagnostics-v1"
QUALITY_DIMENSIONS = (
    "visual_specificity", "coverage", "coherence", "precision",
    "conciseness", "interpretive_restraint",
)


def factual_reliability_summary(verdicts: Sequence[ClaimVerdict],
                                interpretive_candidates: Sequence[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """Count evidence states without turning interpretations into false claims."""
    counts = {state: 0 for state in (SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED)}
    for verdict in verdicts:
        counts[verdict.status] = counts.get(verdict.status, 0) + 1
    return {
        "assertion_count": len(verdicts),
        "status_counts": counts,
        # `ClaimVerdict.verified` is a compatibility field and does not mean
        # human-confirmed truth; name the count according to what it records.
        "independent_evidence_present_count": sum(bool(v.verified) for v in verdicts),
        "model_assisted_only_count": sum(bool(v.evidence) and not bool(v.verified) for v in verdicts),
        "interpretive_candidates": [dict(row) for row in interpretive_candidates],
        "interpretive_candidates_are_not_automatically_unsupported": True,
    }


def assess_caption_quality(caption: str, claims: Sequence[Claim] = (),
                           parser_debug: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Return dimension-separated 1–5 heuristic diagnostics and their raw basis.

    The scales are intentionally transparent, uncalibrated engineering
    diagnostics. Caption length is recorded but never increases any score.
    """
    parser_debug = parser_debug or {}
    words = re.findall(r"[\w'-]+", str(caption).casefold())
    bigrams = list(zip(words, words[1:]))
    duplicate_bigrams = sum(max(0, count - 1) for count in Counter(bigrams).values())
    interpretive = list(parser_debug.get("interpretive_candidates") or ())
    rejected = list(parser_debug.get("rejected_fragments") or ())
    malformed_candidates = [r for r in rejected if r.get("candidate_type") in {
        "malformed_visual_candidate", "incomplete_object", "incomplete_relation",
        "incomplete_attribute", "modifier_only_phrase", "unclassified_fragment",
    }]
    accepted_text = [" ".join(re.findall(r"[\w'-]+", c.text.casefold())) for c in claims]
    def was_recovered(row: Mapping[str, Any]) -> bool:
        fragment = " ".join(re.findall(r"[\w'-]+", str(row.get("fragment", "")).casefold()))
        if not fragment:
            return False
        return any(re.search(r"(?<!\w)" + re.escape(fragment) + r"(?!\w)", text) for text in accepted_text)
    recovered = [r for r in malformed_candidates if was_recovered(r)]
    malformed = [r for r in malformed_candidates if not was_recovered(r)]
    objects = {(c.subject or c.value).casefold() for c in claims if c.kind == "object"}
    attributes = {(c.subject.casefold(), c.value.casefold()) for c in claims if c.kind == "attribute"}
    actions = {(c.subject.casefold(), c.value.casefold(), c.object.casefold())
               for c in claims if c.kind == "action"}
    relations = {(c.subject.casefold(), c.value.casefold(), c.object.casefold())
                 for c in claims if c.kind == "relation"}
    scenes = {(c.value or c.subject).casefold() for c in claims if c.kind == "scene"}
    covered_kinds = {c.kind for c in claims if c.kind in {"object", "attribute", "action", "relation", "scene", "text", "count"}}

    # Equal-scale, capped rules expose the raw inputs. They are not calibrated
    # human judgments and no overall value is fed into factual selection.
    specificity_signals = len(objects) + len(attributes) + len(actions) + len(relations) + len(scenes)
    scores = {
        "visual_specificity": min(5.0, 1.0 + min(4, specificity_signals) * 0.8),
        "coverage": min(5.0, 1.0 + min(4, len(covered_kinds)) * 1.0),
        "coherence": max(1.0, 5.0 - min(4, len(malformed)) * 1.0),
        "precision": max(1.0, 5.0 - min(4, len(malformed)) * 0.5),
        "conciseness": max(1.0, 5.0 - min(4, duplicate_bigrams) * 1.0),
        "interpretive_restraint": max(1.0, 5.0 - min(4, len(interpretive)) * 1.0),
    }
    return {
        "policy_id": CAPTION_QUALITY_POLICY_ID,
        "status": "uncalibrated_automated_diagnostic",
        "dimension_scores_1_to_5": scores,
        "equal_dimension_mean": round(sum(scores.values()) / len(QUALITY_DIMENSIONS), 3),
        "dimension_score_interpretation": "heuristic diagnostic only; not human-rated, calibrated, or evidence of correctness",
        "raw_features": {
            "word_count_informational_only": len(words),
            "unique_object_assertions": len(objects),
            "unique_attribute_assertions": len(attributes),
            "unique_action_assertions": len(actions),
            "unique_relation_assertions": len(relations),
            "unique_scene_assertions": len(scenes),
            "claim_kinds_covered": sorted(covered_kinds),
            "duplicate_adjacent_bigrams": duplicate_bigrams,
            "malformed_or_incomplete_parser_candidates": len(malformed),
            "intermediate_fragments_recovered_as_accepted_claims": len(recovered),
            "recovered_parser_fragments": [r.get("fragment") for r in recovered],
            "interpretive_candidate_count": len(interpretive),
            "interpretive_candidates": interpretive,
        },
        "limitations": [
            "Automated scores are not calibrated caption-quality judgments.",
            "A higher diagnostic does not establish factual reliability or human preference.",
            "Word count is informational and does not improve any score.",
            "Interpretive content is flagged for review and is not automatically called false.",
        "Coherence and precision proxies depend partly on a shallow parser and are not human linguistic judgments.",
        ],
    }


def compare_caption_quality(assessments: Mapping[str, Mapping[str, Any]],
                            human_preference: Optional[str] = None,
                            provisional_preference: Optional[str] = None,
                            human_preference_provenance: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Compare candidates separately from factual eligibility.

    Human annotation, when supplied, determines the quality preference. In its
    absence an explicit equal-dimension mean can name only a *provisional*
    heuristic preference. That value is never used to authorize final
    selection.
    """
    if human_preference:
        if human_preference not in assessments:
            raise ValueError("human preference must identify one assessed candidate")
        return {"policy_id": CAPTION_QUALITY_POLICY_ID,
                "preferred_candidate": human_preference,
                "status": "caller_supplied_preference_unverified",
                "preference_kind": "human_pairwise_preference_input",
                "human_annotation_source": "caller-supplied preference; provenance unverified",
                "human_preference_provenance": dict(human_preference_provenance or {}),
                "provenance_metadata_supplied": bool(human_preference_provenance),
                "provenance_status": ("caller_supplied_provenance_metadata_unverified"
                                      if human_preference_provenance else "unverified_caller_supplied"),
                "annotation_record_verified": False,
                "verified_locked_adjudication": False,
                "scores_are_not_used": True}
    if provisional_preference:
        if provisional_preference not in assessments:
            raise ValueError("provisional preference must identify one assessed candidate")
        return {"policy_id": CAPTION_QUALITY_POLICY_ID,
                "preferred_candidate": provisional_preference,
                "status": "caller_supplied_provisional_quality_assessment",
                "assessment_source": "caller-supplied uncalibrated quality assessment; not human annotation",
                "scores_are_not_used": True,
                "warning": "This records a provisional quality judgment only; it cannot override evidence eligibility or final selection."}
    means = {key: value.get("equal_dimension_mean") for key, value in assessments.items()
             if isinstance(value.get("equal_dimension_mean"), (int, float))}
    if not means:
        return {"policy_id": CAPTION_QUALITY_POLICY_ID, "preferred_candidate": None,
                "status": "not_assessed", "reason": "no candidate diagnostics supplied"}
    best = max(means.values())
    winners = sorted(key for key, score in means.items() if score == best)
    if len(winners) != 1:
        return {"policy_id": CAPTION_QUALITY_POLICY_ID, "preferred_candidate": None,
                "status": "provisional_tie", "dimension_means": means,
                "reason": "equal uncalibrated diagnostic means; no unique candidate preference"}
    return {"policy_id": CAPTION_QUALITY_POLICY_ID,
            "preferred_candidate": winners[0],
            "status": "provisional_uncalibrated_diagnostic_preference",
            "dimension_means": means,
            "aggregation": "arithmetic mean of six equally weighted diagnostic dimensions",
            "warning": "provisional heuristic only; not human preference and cannot override factual eligibility"}


def build_selection_axes(evidence_preferred: Optional[str],
                         quality_comparison: Mapping[str, Any],
                         final_selected: Optional[str],
                         human_quality_preference: Optional[str] = None) -> Dict[str, Any]:
    """Expose the two assessment axes and the final evidence-gated decision."""
    quality_preferred = quality_comparison.get("preferred_candidate")
    return {
        "policy_id": CAPTION_QUALITY_POLICY_ID,
        "evidence_preferred_candidate": evidence_preferred,
        "caption_quality_preferred_candidate": quality_preferred,
        "caption_quality_status": quality_comparison.get("status", "not_assessed"),
        "caption_quality_comparison": dict(quality_comparison),
        "final_selected_candidate": final_selected,
        "human_quality_preference_available": bool(human_quality_preference),
        "final_policy": (
            "A candidate must pass the factual evidence and original-detail retention gate. Human pairwise quality judgments may choose among eligible candidates. "
            "Without human ratings, provisional diagnostics are reported but do not promote a candidate; preserve the evidence-preferred choice."
        ),
    }


def resolve_final_selection(evidence_preferred: str, evidence_rationale: str,
                            human_preference: Optional[str], eligible_candidates: Sequence[str]) -> Dict[str, Any]:
    """Resolve final choice without allowing a caller preference past evidence eligibility."""
    selected = evidence_preferred
    changed = bool(human_preference and human_preference in set(eligible_candidates)
                   and human_preference != evidence_preferred)
    applied = bool(human_preference and human_preference in set(eligible_candidates))
    if applied:
        selected = str(human_preference)
        rationale = (f"Eligible caller-supplied human preference selected `{selected}` among evidence-eligible candidates; "
                     "provenance is unverified.") if changed else f"Evidence policy and eligible human preference selected `{selected}`; provenance is unverified."
    elif human_preference:
        rationale = f"Evidence policy selected `{selected}`. Caller preference was not applied because it is not evidence-eligible."
    else:
        rationale = f"Evidence policy selected `{selected}`. {evidence_rationale}"
    return {"selected": selected, "changed_by_human_preference": changed,
            "human_preference_applied": applied, "evidence_selector_rationale": evidence_rationale,
            "final_selection_rationale": rationale}
