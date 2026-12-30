#!/usr/bin/env python
"""Replay E/F/G target rankings from saved TAVCI JSON/CSV data without inference."""
from __future__ import annotations

import argparse
import csv
from dataclasses import fields
from datetime import datetime, timezone
import hashlib
import json
import platform
import random
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ReplayDiagnosticError(ValueError):
    """Saved data is insufficient or inconsistent for a faithful offline replay."""


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_digest(value: Any, label: str) -> str:
    digest = str(value or "").strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ReplayDiagnosticError(f"missing or invalid {label}; replay is unpaired")
    return digest


def _claim_from_dict(raw: Mapping[str, Any], claim_fields: set[str]):
    from src.vision_types import Claim

    values = {key: value for key, value in raw.items() if key in claim_fields}
    if "qualifiers" in values:
        values["qualifiers"] = tuple(values["qualifiers"] or ())
    claim = Claim(**values)
    expected_key = raw.get("assertion_key")
    if expected_key and claim.assertion_key != expected_key:
        raise ReplayDiagnosticError(f"claim assertion key changed during reconstruction: {raw.get('record_id')}")
    expected_record = raw.get("record_id")
    if expected_record and claim.record_id != expected_record:
        raise ReplayDiagnosticError(f"claim record ID changed during reconstruction: {expected_record}")
    return claim


def _verdict_from_dict(raw: Mapping[str, Any], claim_fields: set[str]):
    from src.vision_types import ClaimVerdict

    claim = _claim_from_dict(raw["claim"], claim_fields)
    return ClaimVerdict(claim, str(raw["status"]), bool(raw.get("verified")),
                        float(raw.get("support") or 0), float(raw.get("contradiction") or 0),
                        [], str(raw.get("rationale") or ""), raw.get("broadened_to"))


def _prepare_rankers(data: Mapping[str, Any], seed: int):
    """Reconstruct only saved claim/evidence structures; never instantiate a model."""
    from src.tavci import (ClaimOccurrence, ClaimTrajectory, DEFAULT_SELECTOR_WEIGHTS,
                          DEFAULT_UNCERTAINTY_WEIGHTS, SELECTOR_ALGORITHM_ID,
                          SELECTOR_ALGORITHM_VERSION, rank_targeted_claims)
    from src.text_matching import TextMatcher
    from src.vision_types import BBox, Detection, Claim

    tavci = data.get("tavci") or {}
    experiment = data.get("experiment_config") or {}
    selector = experiment.get("selector") or {}
    context = tavci.get("original_evidence_context") or {}
    context_hash = _require_digest(tavci.get("original_evidence_context_sha256"), "original_evidence_context_sha256")
    nested_hash = _require_digest(context.get("sha256"), "context.sha256")
    if context_hash != nested_hash:
        raise ReplayDiagnosticError("top-level and nested evidence-context hashes disagree; replay is unpaired")
    hash_payload = {key: value for key, value in context.items() if key not in {"sha256", "independence_note"}}
    if _sha256_bytes(_json_bytes(hash_payload)) != context_hash:
        raise ReplayDiagnosticError("saved original-evidence context does not match its SHA-256; refusing replay")
    pixel_hash = _require_digest(context.get("source_image_sha256"), "original image pixel SHA-256")

    if selector.get("algorithm_id") != SELECTOR_ALGORITHM_ID or selector.get("algorithm_version") != SELECTOR_ALGORITHM_VERSION:
        raise ReplayDiagnosticError("saved TAVCI selector ID/version does not match the installed selector implementation")
    weights = selector.get("weights")
    if not isinstance(weights, dict) or weights != DEFAULT_SELECTOR_WEIGHTS:
        raise ReplayDiagnosticError("Run 9 E weights are missing or differ from the frozen default selector weights")
    k = selector.get("target_claim_limit_k")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ReplayDiagnosticError("Run 9 has no valid recorded target K")
    if selector.get("random_seed") is not None:
        recorded_seed = int(selector["random_seed"])
        if recorded_seed != seed:
            raise ReplayDiagnosticError(f"explicit replay seed {seed} conflicts with recorded seed {recorded_seed}")

    candidates = data.get("candidates") or {}
    if "original" not in candidates:
        raise ReplayDiagnosticError("Run 9 is missing the original global candidate")
    claim_fields = {field.name for field in fields(Claim)}
    claims_by_record: dict[str, Any] = {}
    verdicts_by_record: dict[str, Any] = {}
    candidate_claim_keys: dict[str, set[str]] = {}
    for view, candidate in candidates.items():
        view_claims = candidate.get("claims") or []
        view_keys: set[str] = set()
        for raw in view_claims:
            if raw.get("source_type", "global_candidate_caption") != "global_candidate_caption":
                raise ReplayDiagnosticError(f"non-global claim found in candidate {view!r}; crop claims cannot enter replay")
            claim = _claim_from_dict(raw, claim_fields)
            if claim.candidate != view:
                raise ReplayDiagnosticError(f"candidate/view mismatch for {claim.record_id}")
            if claim.record_id in claims_by_record:
                raise ReplayDiagnosticError(f"duplicate global claim record ID {claim.record_id}")
            claims_by_record[claim.record_id] = claim
            view_keys.add(claim.assertion_key)
        candidate_claim_keys[view] = view_keys
        for raw_verdict in candidate.get("verdicts") or []:
            verdict = _verdict_from_dict(raw_verdict, claim_fields)
            if verdict.claim.record_id in verdicts_by_record:
                raise ReplayDiagnosticError(f"duplicate saved verdict for {verdict.claim.record_id}")
            verdicts_by_record[verdict.claim.record_id] = verdict

    original_claims = [claims_by_record[_claim_from_dict(raw, claim_fields).record_id]
                       for raw in candidates["original"].get("claims") or []]
    original_verdicts = [_verdict_from_dict(raw, claim_fields)
                         for raw in candidates["original"].get("verdicts") or []]

    occurrence_rows = tavci.get("claims") or []
    occurrence_by_id = {str(row.get("record_id")): row for row in occurrence_rows}
    if len(occurrence_by_id) != len(occurrence_rows):
        raise ReplayDiagnosticError("duplicate occurrence IDs in saved TAVCI claim ledger")
    if set(occurrence_by_id) != set(claims_by_record):
        raise ReplayDiagnosticError("saved global candidates and TAVCI occurrence ledger do not contain the same records")
    groups = []
    for raw_group in tavci.get("claim_groups") or []:
        occurrences = []
        for record_id in raw_group.get("occurrence_ids") or []:
            row = occurrence_by_id.get(str(record_id))
            claim = claims_by_record.get(str(record_id))
            if row is None or claim is None or row.get("semantic_group_id") != raw_group.get("group_id"):
                raise ReplayDiagnosticError(f"trajectory references a missing or mismatched occurrence: {record_id}")
            occurrences.append(ClaimOccurrence(claim, verdicts_by_record.get(str(record_id)),
                                               str(row["view"]), str(raw_group["group_id"]),
                                               bool(row.get("targeted_inspection")), row.get("targeting") or {}))
        groups.append(ClaimTrajectory(str(raw_group["group_id"]), dict(raw_group.get("semantic_slot") or {}),
                                      occurrences, str(raw_group["trajectory_state"]),
                                      [tuple(pair) for pair in raw_group.get("conflict_pairs") or []]))
    if not groups:
        raise ReplayDiagnosticError("Run 9 has no saved transformation trajectories")

    saved_pool = tavci.get("eligible_target_pool") or []
    saved_pool_keys = [str(row.get("assertion_key") or "") for row in saved_pool]
    if not saved_pool_keys or any(not key for key in saved_pool_keys) or len(set(saved_pool_keys)) != len(saved_pool_keys):
        raise ReplayDiagnosticError("saved eligible assertion pool is empty, incomplete, or contains duplicates")
    candidate_pool_hash = _sha256_bytes(_json_bytes(sorted(saved_pool_keys)))

    detector_rows = context.get("detector", {}).get("detections")
    if not isinstance(detector_rows, list):
        raise ReplayDiagnosticError("saved evidence context lacks detector result records")
    detections = []
    for row in detector_rows:
        box = row.get("box")
        if not isinstance(box, list) or len(box) != 4:
            raise ReplayDiagnosticError("malformed saved detector box in evidence context")
        detections.append(Detection(str(row.get("label") or ""), BBox(*map(float, box)),
                                    None if row.get("score") is None else float(row["score"]),
                                    str(row.get("source") or ""), bool(row.get("simulated")),
                                    str(row.get("family") or "")))

    e_selected, e_pool = rank_targeted_claims(groups, original_verdicts, k, detections=detections,
        matcher=TextMatcher(), original_claims=original_claims, strategy="tavci", weights=weights)
    f_selected, f_pool = rank_targeted_claims(groups, original_verdicts, k, detections=detections,
        matcher=TextMatcher(), original_claims=original_claims, strategy="uncertainty_only")
    g_selected, g_pool = rank_targeted_claims(groups, original_verdicts, k, detections=detections,
        matcher=TextMatcher(), original_claims=original_claims, strategy="random", random_seed=seed)
    expected_pool = set(saved_pool_keys)
    generated_pools = [e_pool, f_pool, g_pool]
    generated_sets = [{row["assertion_key"] for row in pool} for pool in generated_pools]
    if any(keys != expected_pool for keys in generated_sets) or len({tuple(sorted(keys)) for keys in generated_sets}) != 1:
        raise ReplayDiagnosticError("reconstructed E/F/G pools differ from Run 9's saved eligible pool")
    saved_e = tavci.get("targeted_inspections") or []
    saved_e = sorted(saved_e, key=lambda row: int(row.get("rank") or 0))
    if [row["assertion_key"] for row in e_selected] != [row.get("assertion_key") for row in saved_e[:k]]:
        raise ReplayDiagnosticError("replayed E top-K does not match Run 9's saved E selection; refusing outcome transfer")
    original_hashes = {str(claim.source_image_hash).lower() for claim in original_claims if claim.source_image_hash}
    if original_hashes != {pixel_hash}:
        raise ReplayDiagnosticError("original global claims do not match the saved source-image pixel digest")

    return {"tavci": tavci, "experiment": experiment, "selector": selector,
            "context": context, "context_hash": context_hash, "pixel_hash": pixel_hash,
            "candidate_pool_hash": candidate_pool_hash, "pool_keys": sorted(expected_pool),
            "groups": groups, "original_claims": original_claims, "original_verdicts": original_verdicts,
            "detections": detections, "rankings": {"E": e_pool, "F": f_pool, "G": g_pool},
            "selected": {"E": e_selected, "F": f_selected, "G": g_selected},
            "saved_e_inspections": saved_e, "candidate_claim_keys": candidate_claim_keys,
            "seed": int(seed), "k": int(k), "uncertainty_weights": dict(DEFAULT_UNCERTAINTY_WEIGHTS)}


def build_outputs(data: Mapping[str, Any], csv_records: Sequence[Mapping[str, str]], *,
                  seed: int, input_json_sha256: str, input_csv_sha256: str) -> dict[str, Any]:
    """Build rankings and human annotation rows exclusively from the saved artifacts."""
    prepared = _prepare_rankers(data, seed)
    tavci = prepared["tavci"]
    source_occurrences = tavci.get("claims") or []
    global_csv = [row for row in csv_records if row.get("source_type") == "global_candidate_caption"]
    json_global_ids = {str(row.get("record_id")) for row in source_occurrences
                       if row.get("source_type") == "global_candidate_caption"}
    csv_global_ids = {str(row.get("record_id")) for row in global_csv}
    if len(global_csv) != len(csv_global_ids) or csv_global_ids != json_global_ids:
        raise ReplayDiagnosticError("claims CSV global-caption record IDs do not match Run 9 JSON; crop rows are excluded")
    occurrence_index = {str(row["record_id"]): row for row in source_occurrences
                        if row.get("source_type") == "global_candidate_caption"}
    for row in global_csv:
        saved = occurrence_index[str(row["record_id"])]
        expected = {"candidate": str(saved.get("view") or ""),
                    "claim_text": str(saved.get("claim") or ""),
                    "claim_type": str(saved.get("kind") or ""),
                    "canonical_claim_id": str(saved.get("semantic_group_id") or ""),
                    "source_image_hash": str(saved.get("source_image_hash") or "").lower()}
        for field, value in expected.items():
            if str(row.get(field) or "") != value:
                raise ReplayDiagnosticError(f"claims CSV {field} disagrees with Run 9 JSON for {row['record_id']}")
    original_csv_hashes = {str(row.get("source_image_hash") or "").lower() for row in global_csv
                           if row.get("candidate") == "original"}
    if original_csv_hashes != {prepared["pixel_hash"]}:
        raise ReplayDiagnosticError("claims CSV original global rows do not match the JSON source-image pixel digest")

    run_config = prepared["experiment"].get("selector") or {}
    original_file_sha = None
    image_id = "run9_" + prepared["pixel_hash"][:16]
    claim_meta: dict[str, dict[str, Any]] = {}
    group_meta: dict[str, dict[str, Any]] = {}
    for occurrence in source_occurrences:
        claim_meta[str(occurrence["record_id"])] = occurrence
    for group in prepared["tavci"].get("claim_groups") or []:
        for key in group.get("assertion_keys") or []:
            group_meta.setdefault(str(key), {"group_id": group["group_id"],
                "trajectory_state": group["trajectory_state"], "views": list(group.get("views") or [])})
    saved_inspections = {str(row["assertion_key"]): row for row in prepared["saved_e_inspections"]}
    selected_rows: dict[str, list[dict[str, Any]]] = {}
    ranking_rows: list[dict[str, Any]] = []
    selector_summaries = {}
    for strategy in ("E", "F", "G"):
        internal = prepared["rankings"][strategy]
        chosen = prepared["selected"][strategy]
        chosen_keys = {row["assertion_key"] for row in chosen}
        normalized = []
        uncertainty_keys = {"original_uncertainty", "claim_importance", "inspectability", "original_localization"}
        for row in internal:
            claim = row["claim"]
            occurrence = next((claim_meta.get(record_id) for record_id, item in claim_meta.items()
                              if item.get("assertion_key") == row["assertion_key"] and item.get("view") == row["view"]), None)
            baseline = row.get("original_verdict")
            uncertain = (baseline is None or not baseline.get("verified") or
                         baseline.get("status") in {"uncertain", "partial"})
            components = dict(row.get("priority_components") or {})
            if strategy == "F" and not set(components).issubset(uncertainty_keys):
                raise ReplayDiagnosticError("F selector emitted a transformation-dependent feature")
            output_row = {
                "strategy": strategy, "rank": int(row["rank"]), "selected_at_k": row["assertion_key"] in chosen_keys,
                "assertion_key": str(row["assertion_key"]), "claim_id": str(row["assertion_key"]),
                "claim_text": claim.text, "claim_type": claim.kind,
                "trajectory": group_meta.get(str(row["assertion_key"]), {"group_id": row["group_id"],
                    "trajectory_state": row.get("trajectory_state"), "views": row.get("source_views", [])}),
                "source_view_ids": list(row.get("source_views") or []),
                "original_uncertainty": bool(uncertain), "original_baseline_status": baseline.get("status") if baseline else None,
                "importance": claim.importance,
                "absent_from_original_global_caption": bool(row.get("absent_from_original_global_caption")),
                "heuristic_priority": float(row["heuristic_priority"]),
                "selection_features": components, "selection_reasons": list(row.get("selection_reasons") or []),
                "evidence_context_hash": prepared["context_hash"],
                "candidate_pool_hash": prepared["candidate_pool_hash"],
                "image_id": image_id, "original_image_pixel_sha256": prepared["pixel_hash"],
            }
            if strategy == "E":
                actual = saved_inspections.get(output_row["assertion_key"]) if output_row["selected_at_k"] else None
                output_row["actual_run9_inspection"] = ({
                    "performed_for_strategy": True,
                    "inspection_status": actual.get("inspection_status"),
                    "inspection_completed": bool(actual.get("inspection_completed")),
                    "inspection_resolved": bool(actual.get("inspection_resolved")),
                    "calls_used": int(actual.get("calls_used") or 0),
                    "inspection_latency_ms": actual.get("inspection_latency_ms"),
                    "inspected_image": actual.get("inspected_image"),
                } if actual else {"performed_for_strategy": False, "inspection_status": "not_selected_by_run9_E"})
            else:
                # Deliberately no reference to E's result, verdict, or inspection state.
                output_row["actual_inspection"] = {"performed_for_strategy": False,
                    "status": "not_performed_for_this_replayed_strategy"}
            normalized.append(output_row)
            ranking_rows.append(output_row)
        selected_rows[strategy] = [row for row in normalized if row["selected_at_k"]]
        selector_summaries[strategy] = {
            "selector_id": prepared["selector"].get("algorithm_id"),
            "selector_version": prepared["selector"].get("algorithm_version"),
            "selected_count": len(selected_rows[strategy]), "pool_count": len(normalized),
            "selected_assertion_keys_in_rank_order": [row["assertion_key"] for row in selected_rows[strategy]],
        }

    annotation_order_seed = prepared["seed"] ^ 0x5A17
    annotation_order = list(prepared["pool_keys"])
    random.Random(annotation_order_seed).shuffle(annotation_order)
    global_claim_by_key = {}
    for candidate in data["candidates"].values():
        for raw in candidate.get("claims") or []:
            claim_key = str(raw.get("assertion_key") or "")
            if claim_key in prepared["pool_keys"]:
                global_claim_by_key.setdefault(claim_key, raw)
    template_rows = []
    for order, key in enumerate(annotation_order, 1):
        raw = global_claim_by_key.get(key)
        if raw is None:
            raise ReplayDiagnosticError(f"eligible pool assertion has no global-caption claim record: {key}")
        template_rows.append({"annotation_order": order, "image_id": image_id,
            "original_image_pixel_sha256": prepared["pixel_hash"], "claim_id": key,
            "assertion_key": key, "claim_text": raw.get("text", ""), "claim_type": raw.get("kind", ""),
            "truth": "", "importance": "", "absent_from_original_global_caption": "", "notes": ""})

    selected_key_sets = {strategy: {row["assertion_key"] for row in rows}
                         for strategy, rows in selected_rows.items()}
    pairwise = {}
    for left, right in (("E", "F"), ("E", "G"), ("F", "G")):
        shared = selected_key_sets[left] & selected_key_sets[right]
        pairwise[f"{left}_vs_{right}"] = {"intersection_count": len(shared),
            "left_only_count": len(selected_key_sets[left] - selected_key_sets[right]),
            "right_only_count": len(selected_key_sets[right] - selected_key_sets[left]),
            "intersection_assertion_keys": sorted(shared)}
    prior_inspections = prepared["saved_e_inspections"][:prepared["k"]]
    e_actual = {"applicable": True, "source": "Run 9 saved E inspection records",
        "selected_count": len(prior_inspections),
        "completed_count": sum(bool(row.get("inspection_completed")) for row in prior_inspections),
        "resolved_count": sum(bool(row.get("inspection_resolved")) for row in prior_inspections),
        "model_calls": sum(int(row.get("calls_used") or 0) for row in prior_inspections),
        "resolution_definition": "completed inspection plus verified binary outcome with independent evidence"}
    actual_inspections = {"E": e_actual,
        "F": {"applicable": False, "status": "ranked only; no F inspections were run", "completed_count": None, "resolved_count": None},
        "G": {"applicable": False, "status": "ranked only; no G inspections were run", "completed_count": None, "resolved_count": None}}
    comparison = {
        "schema": "tavci_offline_selector_comparison_v1", "image_id": image_id,
        "original_image_pixel_sha256": prepared["pixel_hash"],
        "candidate_pool_hashes_match": len({row["candidate_pool_hash"] for row in ranking_rows}) == 1,
        "candidate_pool_hash": prepared["candidate_pool_hash"],
        "evidence_context_hashes_match": len({row["evidence_context_hash"] for row in ranking_rows}) == 1,
        "evidence_context_hash": prepared["context_hash"], "K": prepared["k"], "G_seed": prepared["seed"],
        "selected_counts": {key: value["selected_count"] for key, value in selector_summaries.items()},
        "top_k_selections_differ": len({frozenset(keys) for keys in selected_key_sets.values()}) > 1,
        "pairwise_top_k_overlap": pairwise,
        "human_annotation_metrics": {key: None for key in ("unsupported_claim_yield_at_k",
            "supported_new_detail_yield_at_k", "target_coverage_at_k")},
        "human_annotation_metrics_status": "not calculated; annotation_template.csv is blank",
        "actual_inspections": actual_inspections,
        "warning": "One-image ranking replay only; F/G inherit no E inspection outcomes and no statistical research conclusion is supported.",
    }
    now = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    manifest = {
        "schema": "tavci_offline_replay_manifest_v1", "run_label": "Run 9", "created_at_utc": now,
        "input_files": {"understanding_json_sha256": input_json_sha256, "claims_csv_sha256": input_csv_sha256},
        "original_image": {"image_id": image_id, "pixel_sha256": prepared["pixel_hash"],
            "file_sha256": original_file_sha, "file_sha256_available": False,
            "identity_note": "Run 9 exports contain a decoded RGB pixel digest, not the original image file digest or a source image_id."},
        "eligible_assertion_count": len(prepared["pool_keys"]), "candidate_pool_hash": prepared["candidate_pool_hash"],
        "evidence_context_hash": prepared["context_hash"],
        "recorded_evidence_context": prepared["context"],
        "recorded_K": prepared["k"], "recorded_targeted_call_budget": run_config.get("targeted_call_budget"),
        "selector_configuration": {
            "E": {"id": prepared["selector"].get("algorithm_id"),
                  "version": prepared["selector"].get("algorithm_version"),
                  "weights": dict(prepared["selector"].get("weights") or {})},
            "F": {"id": prepared["selector"].get("algorithm_id"),
                  "version": prepared["selector"].get("algorithm_version"),
                  "strategy": "uncertainty_only", "weights": prepared["uncertainty_weights"],
                  "excluded_features": ["cross_view_conflict", "transformation_only_appearance", "disappearance"]},
            "G": {"id": prepared["selector"].get("algorithm_id"),
                  "version": prepared["selector"].get("algorithm_version"),
                  "strategy": "random", "seed": prepared["seed"], "seed_origin": "explicit --seed argument"}},
        "annotation_order_seed": annotation_order_seed,
        "software": {"python": platform.python_version(),
            "experiment_config_schema": prepared["experiment"].get("schema_version"),
            "selector_id": prepared["selector"].get("algorithm_id"),
            "selector_version": prepared["selector"].get("algorithm_version"),
            "implementation": "existing src.tavci.rank_targeted_claims"},
        "execution_guarantees": {"model_inference": False, "model_initialization": False,
            "external_network_calls": False, "cloud_services": False, "source_artifacts_modified": False},
        "diagnostics": {"random_seed_in_Run9": None,
            "random_seed_resolution": f"explicit replay seed {prepared['seed']} supplied; not inferred from Run 9",
            "csv_global_occurrence_count": len(global_csv), "csv_supplemental_rows_excluded": len(csv_records) - len(global_csv),
            "saved_eligible_pool_reconstruction_verified": True,
            "E_top_K_matches_saved_Run9_selection": True,
            "evidence_context_hash_recomputed_and_verified": True},
    }
    return {"rankings": {"schema": "tavci_offline_rankings_v1", "K": prepared["k"],
                         "candidate_pool_hash": prepared["candidate_pool_hash"],
                         "evidence_context_hash": prepared["context_hash"],
                         "selectors": selector_summaries, "rankings": ranking_rows},
            "rankings_csv_rows": ranking_rows, "comparison": comparison,
            "annotation_rows": template_rows, "manifest": manifest,
            "report": _render_report(prepared, selector_summaries, selected_rows, pairwise,
                                     actual_inspections, comparison, input_json_sha256, input_csv_sha256)}


def _render_report(prepared, summaries, selected_rows, pairwise, actual_inspections, comparison,
                   input_json_sha256, input_csv_sha256) -> str:
    lines = ["# Run 9 offline E/F/G selector replay", "",
        "This is a ranking-only replay from saved exports. No model was initialized and no inference, network call, or cloud service was used.", "",
        "## Data availability", "",
        f"- Eligible unique assertions: **{len(prepared['pool_keys'])}**; pool hash: `{prepared['candidate_pool_hash']}`.",
        f"- Original RGB pixel SHA-256: `{prepared['pixel_hash']}`; original image file SHA-256 and source image ID were not included in these exports.",
        f"- Evidence-context SHA-256: `{prepared['context_hash']}`; verified against the saved context payload.",
        f"- Recorded K: **{prepared['k']}**; G seed was absent from Run 9 and supplied explicitly for this replay: **{prepared['seed']}**.",
        f"- Input JSON SHA-256: `{input_json_sha256}`.", f"- Input CSV SHA-256: `{input_csv_sha256}`.", "",
        "## Rankings", ""]
    for strategy in ("E", "F", "G"):
        lines.append(f"### {strategy}")
        lines.append(f"Selected **{summaries[strategy]['selected_count']}** of {summaries[strategy]['pool_count']} claims (K={prepared['k']}).")
        for row in selected_rows[strategy]:
            lines.append(f"{row['rank']}. `{row['assertion_key'][:12]}` — {row['claim_text']}")
        lines.append("")
    lines.extend(["Pairwise top-K overlap:", ""])
    for pair, values in pairwise.items():
        lines.append(f"- {pair}: {values['intersection_count']} shared; {values['left_only_count']} / {values['right_only_count']} strategy-specific.")
    lines.extend(["", f"Top-K selections differ across strategies: **{comparison['top_k_selections_differ']}**.",
        "", "## Inspections and next annotations", "",
        f"- E: Run 9 records {actual_inspections['E']['completed_count']} completed and {actual_inspections['E']['resolved_count']} resolved inspections among {actual_inspections['E']['selected_count']} selected; recorded targeted model calls: {actual_inspections['E']['model_calls']}.",
        "- F and G: ranking only. They have no actual inspections in this replay; E's outcomes were not copied.",
        "- Human truth, importance, and absence-from-original labels are still needed for every eligible claim. Open the exact original image matching the pixel digest above; the image file itself was not part of the supplied exports or replay outputs. Use `annotation_template.csv`; the order is independently shuffled and contains no selector features, strategy, or rank. Allowed truth labels: supported, unsupported, ambiguous, not visually determinable; importance: high, medium, low; absence: true/false.",
        "- Unsupported yield@K, supported-new-detail yield@K, and target coverage@K remain uncalculated until those human labels are supplied.",
        "", "This is a one-image replay, not a statistically meaningful study and not evidence that the research hypothesis is supported.", ""])
    return "\n".join(lines)


def run_replay(json_path: Path, csv_path: Path, output_dir: Path, seed: int) -> dict[str, Any]:
    json_path, csv_path, output_dir = json_path.resolve(strict=True), csv_path.resolve(strict=True), output_dir.resolve()
    json_bytes = json_path.read_bytes()
    csv_bytes = csv_path.read_bytes()
    data = json.loads(json_bytes.decode("utf-8-sig"))
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"candidate", "record_id", "source_type", "source_image_hash"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ReplayDiagnosticError(f"claims CSV lacks required columns: {sorted(required - set(reader.fieldnames or []))}")
        csv_records = list(reader)
    outputs = build_outputs(data, csv_records, seed=int(seed),
                            input_json_sha256=_sha256_bytes(json_bytes),
                            input_csv_sha256=_sha256_bytes(csv_bytes))
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "rankings.json").write_text(json.dumps(outputs["rankings"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fieldnames = ["strategy", "rank", "selected_at_k", "assertion_key", "claim_text", "claim_type",
        "trajectory", "source_view_ids", "original_uncertainty", "original_baseline_status", "importance",
        "absent_from_original_global_caption", "heuristic_priority", "selection_features", "selection_reasons",
        "evidence_context_hash", "candidate_pool_hash", "image_id", "original_image_pixel_sha256",
        "actual_run9_inspection", "actual_inspection"]
    with (output_dir / "rankings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in outputs["rankings_csv_rows"]:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    (output_dir / "selector_comparison.json").write_text(json.dumps(outputs["comparison"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    annotation_fields = ["annotation_order", "image_id", "original_image_pixel_sha256", "claim_id", "assertion_key",
        "claim_text", "claim_type", "truth", "importance", "absent_from_original_global_caption", "notes"]
    with (output_dir / "annotation_template.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=annotation_fields)
        writer.writeheader()
        writer.writerows(outputs["annotation_rows"])
    (output_dir / "replay_manifest.json").write_text(json.dumps(outputs["manifest"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "replay_report.md").write_text(outputs["report"], encoding="utf-8")
    if _sha256_file(json_path) != outputs["manifest"]["input_files"]["understanding_json_sha256"]:
        raise AssertionError("understanding JSON changed during replay")
    if _sha256_file(csv_path) != outputs["manifest"]["input_files"]["claims_csv_sha256"]:
        raise AssertionError("claims CSV changed during replay")
    return outputs["manifest"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--understanding", required=True, type=Path, help="saved understanding JSON; read-only")
    parser.add_argument("--claims", required=True, type=Path, help="saved claims CSV; read-only")
    parser.add_argument("--output", required=True, type=Path, help="replay output directory")
    parser.add_argument("--seed", required=True, type=int,
                        help="explicit reproducible G seed (required if Run 9 did not record one)")
    args = parser.parse_args(argv)
    try:
        manifest = run_replay(args.understanding, args.claims, args.output, args.seed)
    except (ReplayDiagnosticError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Offline replay written to {args.output.resolve()}")
    print(f"K={manifest['recorded_K']}; pool={manifest['eligible_assertion_count']}; seed={manifest['selector_configuration']['G']['seed']}")
    print("No inference/model initialization/external network calls were performed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
