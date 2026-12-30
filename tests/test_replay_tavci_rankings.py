import csv
import hashlib
import json
import random

import pytest

from src.tavci import (ClaimOccurrence, ClaimTrajectory, DEFAULT_SELECTOR_WEIGHTS,
                       align_claims, rank_targeted_claims)
from src.text_matching import TextMatcher
from src.vision_types import (BBox, Claim, ClaimVerdict, Detection, PARTIAL,
                              SUPPORTED, UNCERTAIN)
from scripts.replay_tavci_rankings import ReplayDiagnosticError, build_outputs, run_replay


def _fixture():
    pixel_hash = hashlib.sha256(b"run9-original-pixels").hexdigest()
    transformed_hash = hashlib.sha256(b"run9-gamma-pixels").hexdigest()
    original = [
        Claim("o1", "a red car is visible", "object", "car", "car", importance="high",
              candidate="original", source_image_hash=pixel_hash, view_id="original:global"),
        Claim("o2", "the car is red", "attribute", "car", "red", importance="medium",
              candidate="original", property_name="color", source_image_hash=pixel_hash,
              view_id="original:global"),
    ]
    gamma = [
        Claim("g1", "a red car is visible", "object", "car", "car", importance="high",
              candidate="gamma", source_image_hash=transformed_hash, transformation_id="gamma",
              view_id="gamma:global"),
        Claim("g2", "the car is blue", "attribute", "car", "blue", importance="medium",
              candidate="gamma", property_name="color", source_image_hash=transformed_hash,
              transformation_id="gamma", view_id="gamma:global"),
        Claim("g3", "there is a sword", "object", "sword", "sword", importance="medium",
              candidate="gamma", source_image_hash=transformed_hash, transformation_id="gamma",
              view_id="gamma:global"),
    ]
    original_verdicts = [ClaimVerdict(original[0], UNCERTAIN, False, 0, 0),
                         ClaimVerdict(original[1], SUPPORTED, True, .8, 0)]
    gamma_verdicts = [ClaimVerdict(claim, UNCERTAIN, False, 0, 0) for claim in gamma]
    claims_by_view = {"original": original, "gamma": gamma}
    trajectories, occurrences = align_claims(claims_by_view)
    verdict_by_record = {v.claim.record_id: v for v in original_verdicts + gamma_verdicts}
    for occurrence in occurrences:
        occurrence.verdict = verdict_by_record.get(occurrence.claim.record_id)
    detections = [Detection("car", BBox(10, 10, 70, 60), .9, "owlv2", False, "detector:owlv2")]
    e_selected, e_pool = rank_targeted_claims(trajectories, original_verdicts, 2,
        detections=detections, matcher=TextMatcher(), original_claims=original,
        strategy="tavci", weights=DEFAULT_SELECTOR_WEIGHTS)
    groups = [trajectory.to_dict() for trajectory in trajectories]
    assertion_rows = [occurrence.to_dict() for occurrence in occurrences]
    pool_rows = [{"assertion_key": item["assertion_key"], "claim_id": item["claim"].record_id,
        "claim": item["claim"].text, "kind": item["claim"].kind,
        "source_view_ids": list(item.get("source_views", [])), "semantic_group_id": item["group_id"],
        "trajectory_state": item["trajectory_state"],
        "absent_from_original_global_caption": item["absent_from_original_global_caption"],
        "original_image_baseline_verdict": item["original_verdict"]} for item in e_pool]
    context_payload = {"schema": "test-context-v1", "source_image_sha256": pixel_hash,
        "detector": {"detections": [{**d.to_dict(), "family": d.family} for d in detections]},
        "ocr": {"ran": False, "engine": None, "family": None, "result": None}}
    context_hash = hashlib.sha256(json.dumps(context_payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    context = {**context_payload, "sha256": context_hash, "independence_note": "saved context"}
    saved_targets = [{"assertion_key": item["assertion_key"], "rank": index,
        "inspection_status": "completed_model_free", "inspection_completed": True,
        "inspection_resolved": index == 1, "calls_used": 0, "inspection_latency_ms": 1.0,
        "inspected_image": "original"} for index, item in enumerate(e_selected, 1)]
    def candidate(claims, verdicts):
        return {"caption": "saved caption", "claims": [c.to_dict() for c in claims],
                "verdicts": [v.to_dict() for v in verdicts]}
    data = {"candidates": {"original": candidate(original, original_verdicts),
            "gamma": candidate(gamma, gamma_verdicts)},
        "detections": [d.to_dict() for d in detections],
        "experiment_config": {"selector": {"algorithm_id": "tavci-claim-priority",
            "algorithm_version": "1.0.0", "weights": dict(DEFAULT_SELECTOR_WEIGHTS),
            "target_claim_limit_k": 2, "targeted_call_budget": 4, "candidate_caption_overflow_budget": 3,
            "random_seed": None}},
        "tavci": {"claims": assertion_rows, "claim_groups": groups,
            "eligible_target_pool": pool_rows, "targeted_inspections": saved_targets,
            "original_evidence_context": context, "original_evidence_context_sha256": context_hash,
            "inspection_accounting": {"prioritized": 2, "completed": 2, "resolved": 1}}}
    csv_rows = [{"candidate": row["view"], "record_id": row["record_id"],
        "source_type": row["source_type"], "source_image_hash": row["source_image_hash"],
        "claim_text": row["claim"], "claim_type": row["kind"],
        "canonical_claim_id": row["semantic_group_id"]}
        for row in assertion_rows]
    csv_rows.append({"candidate": "original", "record_id": "original:region0:c1",
        "source_type": "supplemental_region_caption", "source_image_hash": pixel_hash,
        "claim_text": "crop-only claim", "claim_type": "object", "canonical_claim_id": "region0"})
    return data, csv_rows, e_selected


def _build(seed=17):
    data, csv_rows, expected_e = _fixture()
    payload = json.dumps(data, ensure_ascii=False).encode()
    csv_payload = json.dumps(csv_rows, ensure_ascii=False).encode()
    outputs = build_outputs(data, csv_rows, seed=seed,
        input_json_sha256=hashlib.sha256(payload).hexdigest(),
        input_csv_sha256=hashlib.sha256(csv_payload).hexdigest())
    return data, csv_rows, outputs, expected_e


def test_offline_replay_does_not_initialize_models(monkeypatch):
    from src.toolbox import Toolbox
    def forbidden(*args, **kwargs):
        raise AssertionError("offline replay must not initialize Toolbox or a model")
    monkeypatch.setattr(Toolbox, "__init__", forbidden)
    _, _, outputs, _ = _build()
    assert outputs["manifest"]["execution_guarantees"]["model_initialization"] is False


def test_selectors_share_exact_pool_and_k_and_e_reuses_saved_selector():
    _, _, outputs, expected_e = _build()
    manifest = outputs["manifest"]
    assert manifest["diagnostics"]["saved_eligible_pool_reconstruction_verified"] is True
    assert manifest["diagnostics"]["E_top_K_matches_saved_Run9_selection"] is True
    assert manifest["diagnostics"]["csv_supplemental_rows_excluded"] == 1
    assert manifest["recorded_K"] == 2
    assert [x["assertion_key"] for x in outputs["rankings"]["rankings"]
            if x["strategy"] == "E" and x["selected_at_k"]] == [x["assertion_key"] for x in expected_e]
    for strategy in "EFG":
        rows = [row for row in outputs["rankings"]["rankings"] if row["strategy"] == strategy]
        assert len(rows) == 3
        assert sum(row["selected_at_k"] for row in rows) == 2
        assert {row["candidate_pool_hash"] for row in rows} == {manifest["candidate_pool_hash"]}
        assert {row["evidence_context_hash"] for row in rows} == {manifest["evidence_context_hash"]}


def test_f_excludes_transformation_features_g_is_seeded_and_rankings_may_differ():
    _, _, first, _ = _build(seed=23)
    _, _, repeated, _ = _build(seed=23)
    _, _, other_seed, _ = _build(seed=24)
    def selected(result, strategy):
        return [row["assertion_key"] for row in result["rankings"]["rankings"]
                if row["strategy"] == strategy and row["selected_at_k"]]
    assert selected(first, "G") == selected(repeated, "G")
    assert selected(first, "G") != selected(other_seed, "G")
    assert set(first["manifest"]["selector_configuration"]["F"]["excluded_features"]) == {
        "cross_view_conflict", "transformation_only_appearance", "disappearance"}
    allowed_f = {"original_uncertainty", "claim_importance", "inspectability", "original_localization"}
    assert all(set(row["selection_features"]).issubset(allowed_f)
               for row in first["rankings"]["rankings"] if row["strategy"] == "F")
    assert len({frozenset(selected(first, strategy)) for strategy in "EFG"}) > 1


def test_replay_does_not_copy_e_inspections_to_f_or_g():
    _, _, outputs, _ = _build()
    rows = outputs["rankings"]["rankings"]
    e_selected = [row for row in rows if row["strategy"] == "E" and row["selected_at_k"]]
    assert sum(row["actual_run9_inspection"]["inspection_completed"] for row in e_selected) == 2
    for strategy in ("F", "G"):
        selected = [row for row in rows if row["strategy"] == strategy and row["selected_at_k"]]
        assert all(row["actual_inspection"] == {"performed_for_strategy": False,
                   "status": "not_performed_for_this_replayed_strategy"} for row in selected)
        assert all("actual_run9_inspection" not in row for row in selected)
        assert outputs["comparison"]["actual_inspections"][strategy]["completed_count"] is None


def test_missing_context_hash_refuses_replay():
    data, csv_rows, _ = _fixture()
    del data["tavci"]["original_evidence_context_sha256"]
    with pytest.raises(ReplayDiagnosticError, match="original_evidence_context_sha256"):
        build_outputs(data, csv_rows, seed=17, input_json_sha256="a" * 64, input_csv_sha256="b" * 64)


def test_replay_outputs_hide_strategy_and_rank_from_annotation_and_leave_labels_blank(tmp_path):
    data, csv_rows, _, _ = _build()
    json_path, csv_path = tmp_path / "understanding.json", tmp_path / "claims.csv"
    json_path.write_text(json.dumps(data), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader(); writer.writerows(csv_rows)
    before = (hashlib.sha256(json_path.read_bytes()).hexdigest(), hashlib.sha256(csv_path.read_bytes()).hexdigest())
    out = tmp_path / "replay"
    run_replay(json_path, csv_path, out, seed=17)
    after = (hashlib.sha256(json_path.read_bytes()).hexdigest(), hashlib.sha256(csv_path.read_bytes()).hexdigest())
    assert before == after
    with (out / "annotation_template.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert not ({"strategy", "rank"} & set(rows[0]))
    assert all(not row[key] for row in rows for key in
               ("truth", "importance", "absent_from_original_global_caption", "notes"))
    assert len({row["annotation_order"] for row in rows}) == 3
