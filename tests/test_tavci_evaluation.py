import pytest

from scripts.score_tavci_eval import load_annotations
from src.tavci_evaluation import paired_bootstrap, score_conditions, score_target_selection, validate_records


def test_paired_a_to_e_scoring_reports_perfect_supported_claim_recall():
    annotations = [{"image_id": "one", "claim_id": "c1", "kind": "object", "truth": "supported"},
                   {"image_id": "one", "claim_id": "c2", "kind": "attribute", "truth": "unsupported"}]
    predictions = [{"image_id": "one", "condition": c,
                    "claims": [{"claim_id": "c1", "decision": "retain"},
                               {"claim_id": "c2", "decision": "reject"}]} for c in "ABCDE"]
    result = score_conditions(annotations, predictions)
    assert result["conditions"]["E"]["claim_precision"] == 1.0
    assert result["conditions"]["E"]["claim_recall"] == 1.0
    assert result["paired_comparisons"]["E_vs_A"]["mean_difference"] == 0.0


def test_scoring_rejects_predictions_without_human_labels():
    with pytest.raises(ValueError, match="no human annotation"):
        score_conditions([], [{"image_id": "one", "condition": "A",
                               "claims": [{"claim_id": "c1", "decision": "retain"}]}])


def test_paired_bootstrap_requires_images_in_both_conditions():
    assert paired_bootstrap({("one", "E"): [(1, 1)]}, "E", "A")["images"] == 0


def test_scoring_counts_missing_caption_claims_as_omissions_and_reports_unknown_telemetry():
    annotations = [{"image_id": "one", "claim_id": "object", "kind": "object", "truth": "supported", "important_object": True},
                   {"image_id": "one", "claim_id": "color", "kind": "attribute", "truth": "unsupported"}]
    predictions = [{"image_id": "one", "condition": "E",
                    "claims": [{"claim_id": "color", "decision": "retain"}], "metrics": {}}]
    result = score_conditions(annotations, predictions)
    assert result["conditions"]["E"]["claim_f1"] == 0.0
    assert result["conditions"]["E"]["important_object_omission_rate"] == 1.0
    assert result["conditions"]["E"]["attribute_accuracy"]["accuracy"] == 0.0
    assert result["telemetry"]["E"]["pipeline_latency_ms_mean"] is None
    assert result["telemetry"]["E"]["per_process_gpu_memory_gb_max"] is None


def test_supported_recall_denominator_excludes_rejected_unsupported_claim():
    annotations = [{"image_id": "one", "claim_id": "positive", "kind": "object", "truth": "supported"},
                   {"image_id": "one", "claim_id": "negative", "kind": "object", "truth": "unsupported"}]
    predictions = [{"image_id": "one", "condition": "A", "claims": [
        {"claim_id": "positive", "decision": "retain"}, {"claim_id": "negative", "decision": "reject"}]}]
    scored = score_conditions(annotations, predictions)
    assert scored["conditions"]["A"]["claim_recall"] == 1.0
    assert scored["per_image_supported_claim_recall"]["A"] == 1.0
    assert scored["per_image_recall"]["A"]["one"] == 1.0


def test_ambiguous_and_unobservable_labels_are_excluded_from_binary_accuracy():
    annotations = [{"image_id": "one", "claim_id": "s", "kind": "attribute", "truth": "supported"},
                   {"image_id": "one", "claim_id": "u", "kind": "attribute", "truth": "unsupported"},
                   {"image_id": "one", "claim_id": "a", "kind": "attribute", "truth": "ambiguous"},
                   {"image_id": "one", "claim_id": "n", "kind": "attribute", "truth": "not_visually_determinable"}]
    claims = [{"claim_id": key, "decision": decision} for key, decision in
              (("s", "retain"), ("u", "reject"), ("a", "retain"), ("n", "reject"))]
    result = score_conditions(annotations, [{"image_id": "one", "condition": "E", "claims": claims}])
    row = result["conditions"]["E"]
    assert row["claims"] == 4 and row["binary_claims"] == 2
    assert row["truth_counts"]["ambiguous"] == 1
    assert row["truth_counts"]["not_assessable"] == 1
    assert row["attribute_accuracy"]["accuracy"] == 1.0


def test_zero_positive_and_zero_negative_denominators_are_reported_as_undefined():
    only_negative = score_conditions([{"image_id": "one", "claim_id": "n", "kind": "object", "truth": "unsupported"}],
                                     [{"image_id": "one", "condition": "A", "claims": [{"claim_id": "n", "decision": "reject"}]}])
    assert only_negative["conditions"]["A"]["claim_recall"] is None
    assert only_negative["conditions"]["A"]["false_reject_rate"] is None
    assert only_negative["per_image_recall"]["A"]["one"] is None
    only_positive = score_conditions([{"image_id": "one", "claim_id": "p", "kind": "object", "truth": "supported"}],
                                     [{"image_id": "one", "condition": "A", "claims": [{"claim_id": "p", "decision": "retain"}]}])
    assert only_positive["conditions"]["A"]["claim_recall"] == 1.0
    assert only_positive["conditions"]["A"]["false_accept_rate"] is None


def test_condition_coverage_and_bootstrap_pairing_exclude_missing_conditions():
    annotations = [{"image_id": image, "claim_id": "p", "kind": "object", "truth": "supported"}
                   for image in ("one", "two")]
    predictions = [{"image_id": "one", "condition": "A", "claims": [{"claim_id": "p", "decision": "retain"}]},
                   {"image_id": "one", "condition": "E", "claims": []},
                   {"image_id": "two", "condition": "A", "claims": [{"claim_id": "p", "decision": "retain"}]}]
    result = score_conditions(annotations, predictions)
    assert result["condition_coverage"]["A"]["complete"] is True
    assert result["condition_coverage"]["E"]["complete"] is False
    assert result["condition_coverage"]["E"]["missing_image_ids"] == ["two"]
    paired = result["paired_comparisons"]["E_vs_A"]
    assert paired["images"] == 1
    assert paired["mean_difference"] == -1.0


def test_paired_bootstrap_uses_per_image_supported_denominator():
    paired = paired_bootstrap({("one", "A"): (1, 1), ("one", "E"): (1, 0)}, "A", "E", iterations=100)
    assert paired["images"] == 1
    assert paired["mean_difference"] == 1.0
    assert paired["ci_95"] == [1.0, 1.0]


def test_missing_supported_output_is_false_negative_but_ambiguous_is_not_binary():
    annotations = [{"image_id": "one", "claim_id": "p", "kind": "relation", "truth": "supported"},
                   {"image_id": "one", "claim_id": "a", "kind": "relation", "truth": "ambiguous"}]
    scored = score_conditions(annotations, [{"image_id": "one", "condition": "B", "claims": []}])
    metrics = scored["conditions"]["B"]
    assert metrics["claim_recall"] == 0.0
    assert metrics["binary_claims"] == 1
    assert metrics["truth_counts"]["ambiguous"] == 1
    assert metrics["relation_accuracy"]["accuracy"] == 0.0


def test_annotation_csv_template_fields_load_into_scorer_schema(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text("image_id,image_sha256,claim_id,claim_text,claim_type,truth,importance,important_object,omitted_important_object,annotator,notes\n"
                    "one,abc,c1,a red car,object,supported,high,true,false,human,clear\n", encoding="utf-8")
    row = load_annotations(path)[0]
    assert row["kind"] == "object"
    assert row["truth"] == "supported"
    assert row["important_object"] is True
    assert row["omitted_important_object"] is False


def test_target_metrics_require_complete_labels_and_keep_ambiguous_slots_in_primary_denominator():
    annotations = [
        {"image_id": "one", "claim_id": "bad", "truth": "contradicted_unsupported"},
        {"image_id": "one", "claim_id": "new", "truth": "supported",
         "supported_and_missing_from_original_caption": "yes"},
        {"image_id": "one", "claim_id": "amb", "truth": "ambiguous"},
        {"image_id": "one", "claim_id": "hidden", "truth": "not_assessable"},
        {"image_id": "one", "claim_id": "other_bad", "truth": "contradicted_unsupported"},
    ]
    selected = [
        {"claim_id": "bad", "calls_used": 1,
         "inspection_completed": True, "inspection_resolved": False, "inspection_latency_ms": 12.5},
        {"claim_id": "new", "calls_used": 1,
         "inspection_completed": True, "inspection_resolved": True, "inspection_latency_ms": 20},
        {"claim_id": "amb"},
        {"claim_id": "hidden"},
    ]
    eligible = [{"claim_id": key} for key in ("bad", "new", "amb", "hidden", "other_bad")]
    predictions = [{"image_id": "one", "condition": "E",
        "target_selection": {"strategy": "tavci", "selected_claims": selected,
                             "eligible_claims": eligible, "target_claim_limit_k": 4,
                             "maximum_targeted_call_budget": 2}}]
    scores = score_target_selection(annotations, predictions)
    row = scores["per_image"]["one"]["E"]
    assert row["primary_score_status"] == "complete"
    # Ambiguous and not-assessable still consume two of the four selected slots.
    assert row["unsupported_claim_yield_at_k"] == 0.25
    assert row["unsupported_claim_yield_at_k_determinate_only"] == 0.5
    assert row["supported_new_detail_yield_at_k"] == 0.25
    assert row["ambiguous_selected_rate_at_k"] == 0.25
    assert row["not_assessable_selected_rate_at_k"] == 0.25
    assert row["target_coverage_at_k"] == 0.5
    assert row["human_determinability_rate"] == 0.5
    assert row["inspection_completion_rate"] == 0.5
    assert row["inspection_resolution_rate"] == 0.25
    assert row["actual_targeted_calls"] == 2
    assert row["actual_targeted_latency_ms"] == 32.5


def test_missing_or_unresolved_selected_annotation_makes_image_selector_score_incomplete():
    annotations = [
        {"image_id": "one", "claim_id": "bad", "truth": "unsupported"},
        {"image_id": "one", "claim_id": "uncertain", "truth": "unresolved"},
    ]
    prediction = {"image_id": "one", "condition": "E", "target_selection": {
        "strategy": "tavci", "selected_claims": [{"claim_id": "bad"}, {"claim_id": "uncertain"},
                            {"claim_id": "missing"}],
        "eligible_claims": [{"claim_id": "bad"}, {"claim_id": "uncertain"}, {"claim_id": "missing"}],
        "target_claim_limit_k": 3}}
    row = score_target_selection(annotations, [prediction])["per_image"]["one"]["E"]
    assert row["primary_score_status"] == "incomplete"
    assert row["unsupported_claim_yield_at_k"] is None
    assert row["unsupported_claim_count_at_k"] is None
    assert row["unscored_target_claim_ids"] == ["uncertain", "missing"]


def test_efg_paired_comparisons_require_equal_image_caption_pool_k_and_call_budget():
    protocol = {"annotation_protocol_id":"TAVCI-CLAIM-ANNOTATION", "annotation_protocol_version":"1.0.0",
        "annotation_protocol_sha256":"a"*64, "annotation_template_version":"2.0.0", "annotation_template_sha256":"b"*64}
    annotations = [{"image_id": "one", "claim_id": key, "truth": truth, **protocol}
                   for key, truth in (("a", "unsupported"), ("b", "supported"))]
    predictions = []
    for condition, selected in (("E", ["a"]), ("F", ["b"]), ("G", ["a"])):
        predictions.append({"image_id": "one", "image_sha256": "img", "condition": condition, **protocol,
            "target_selection": {"efg_paired_pool_valid": True, "caption_bank_sha256": "captions",
                "eligible_pool_sha256": "pool", "eligible_claims_content_sha256": "content",
                "target_claim_limit_k": 1,
                "maximum_targeted_call_budget": 2, "strategy": condition,
                "base_call_budget": 8, "tavci_candidate_extra_call_budget": 3,
                "enhancement_extra_call_budget": 4,
                "original_evidence_context_sha256": "context", **protocol,
                "eligible_claims": [{"claim_id": "a"}, {"claim_id": "b"}],
                "selected_claims": [{"claim_id": key, "calls_used": 1,
                    "absent_from_original_global_caption": key == "b"} for key in selected]}})
    scored = score_target_selection(annotations, predictions, bootstrap_iterations=100)
    assert scored["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 1
    assert scored["paired_comparisons"]["E_vs_G"]["supported_new_detail_yield_at_k"]["mean_difference"] == 0
    predictions[1]["target_selection"]["maximum_targeted_call_budget"] = 3
    mismatch = score_target_selection(annotations, predictions, bootstrap_iterations=10)
    assert mismatch["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 0
    predictions[1]["target_selection"]["maximum_targeted_call_budget"] = 2
    predictions[2]["target_selection"]["original_evidence_context_sha256"] = "different"
    context_mismatch = score_target_selection(annotations, predictions, bootstrap_iterations=10)
    assert context_mismatch["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 0
    predictions[2]["target_selection"]["original_evidence_context_sha256"] = "context"
    predictions[1]["target_selection"]["tavci_candidate_extra_call_budget"] = 5
    budget_mismatch = score_target_selection(annotations, predictions, bootstrap_iterations=10)
    assert budget_mismatch["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 0


def test_efg_pairing_requires_image_caption_pool_and_context_identity_hashes():
    annotations = [{"image_id": "one", "claim_id": "c", "truth": "supported"}]
    predictions = []
    for condition in "EFG":
        predictions.append({"image_id": "one", "image_sha256": "image-hash", "condition": condition,
            "target_selection": {"efg_paired_pool_valid": True, "caption_bank_sha256": "captions",
                "eligible_pool_sha256": "pool", "target_claim_limit_k": 1,
                "maximum_targeted_call_budget": 1, "base_call_budget": 8,
                "tavci_candidate_extra_call_budget": 4, "enhancement_extra_call_budget": 4,
                "original_evidence_context_sha256": "context", "eligible_claims": [{"claim_id": "c"}],
                "selected_claims": [{"claim_id": "c"}]}})
    predictions[1]["target_selection"]["eligible_pool_sha256"] = ""
    scored = score_target_selection(annotations, predictions, bootstrap_iterations=10)
    assert scored["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 0


def test_annotation_and_prediction_image_hashes_must_match_when_present():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "supported", "image_sha256": "a" * 64}]
    prediction = {"image_id": "one", "condition": "A", "image_sha256": "a" * 64, "claims": []}
    validate_records(annotations, [prediction])
    with pytest.raises(ValueError, match="image_sha256 mismatch for image_id 'one'"):
        validate_records(annotations, [{**prediction, "image_sha256": "b" * 64}])


def test_legacy_annotation_and_prediction_rows_without_hashes_remain_valid():
    annotations = [{"image_id": "legacy", "claim_id": "c1", "truth": "supported"}]
    predictions = [{"image_id": "legacy", "condition": "A", "claims": []}]
    validate_records(annotations, predictions)


def test_conflicting_hashes_within_annotation_or_prediction_image_id_are_rejected():
    annotations = [{"image_id": "one", "claim_id": "a", "truth": "supported", "image_sha256": "a" * 64},
                   {"image_id": "one", "claim_id": "b", "truth": "unsupported", "image_sha256": "b" * 64}]
    with pytest.raises(ValueError, match="conflicting annotation image_sha256 for image_id 'one'"):
        validate_records(annotations, [])
    annotations = [{"image_id": "one", "claim_id": "a", "truth": "supported"}]
    predictions = [{"image_id": "one", "condition": "A", "image_sha256": "a" * 64, "claims": []},
                   {"image_id": "one", "condition": "B", "image_sha256": "b" * 64, "claims": []}]
    with pytest.raises(ValueError, match="conflicting prediction image_sha256 for image_id 'one'"):
        validate_records(annotations, predictions)



def test_new_annotation_csv_uses_locked_adjudicated_truth_and_ignores_omission_inventory(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text(
        "record_type,image_id,image_sha256,claim_id,claim_text,claim_type,truth,importance,"
        "supported_and_missing_from_original_caption,annotator_id,adjudication_status,adjudicated_truth\n"
        "eligible_claim,one," + "a" * 64 + ",c1,a claim,object,supported,3,yes,r1,,\n"
        "eligible_claim,one," + "a" * 64 + ",c1,a claim,object,contradicted_unsupported,3,yes,r2,adjudicated,contradicted_unsupported\n"
        "omission_fact,one," + "a" * 64 + ",,missing fact,object,supported,3,not_applicable,r1,adjudicated,supported\n",
        encoding="utf-8",)
    rows = load_annotations(path)
    assert len(rows) == 1
    assert rows[0]["truth"] == "contradicted_unsupported"
    assert rows[0]["supported_and_missing_from_original_caption"] == "yes"
    assert rows[0]["adjudication_status"] == "final"


def test_new_annotation_csv_without_locked_adjudication_is_unresolved(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text(
        "record_type,image_id,claim_id,truth,annotator_id,adjudication_status,adjudicated_truth\n"
        "eligible_claim,one,c1,supported,r1,,\n"
        "eligible_claim,one,c1,supported,r2,,\n", encoding="utf-8")
    rows = load_annotations(path)
    assert len(rows) == 1
    assert rows[0]["truth"] == "unresolved"


def test_new_annotation_csv_rejects_conflicting_final_adjudications(tmp_path):
    path = tmp_path / "annotations.csv"
    path.write_text(
        "record_type,image_id,claim_id,truth,adjudication_status,adjudicated_truth\n"
        "eligible_claim,one,c1,supported,agreement,supported\n"
        "eligible_claim,one,c1,unsupported,adjudicated,contradicted_unsupported\n", encoding="utf-8")
    with pytest.raises(ValueError, match="conflicting final adjudicated truths"):
        load_annotations(path)



def test_incomplete_eligible_pool_makes_unsupported_coverage_unavailable():
    annotations = [
        {"image_id": "one", "claim_id": "selected", "truth": "contradicted_unsupported"},
    ]
    prediction = {"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "selected"}],
        "eligible_claims": [{"claim_id": "selected"}, {"claim_id": "unannotated"}],
        "target_claim_limit_k": 1}}
    row = score_target_selection(annotations, [prediction])["per_image"]["one"]["E"]
    assert row["unsupported_claim_yield_at_k"] == 1.0
    assert row["primary_denominator_source"] == "target_claim_limit_k"
    assert row["target_coverage_at_k"] is None
    assert row["eligible_annotation_complete"] is False
    assert row["eligible_unscored_claim_ids"] == ["unannotated"]


def test_incomplete_selector_annotation_excludes_image_from_paired_bootstrap():
    annotations = [
        {"image_id": "one", "claim_id": "e_target", "truth": "unsupported"},
        {"image_id": "one", "claim_id": "f_target", "truth": "unresolved"},
    ]
    predictions = []
    for condition, claim in (("E", "e_target"), ("F", "f_target"), ("G", "e_target")):
        predictions.append({"image_id": "one", "image_sha256": "img", "condition": condition,
            "target_selection": {"efg_paired_pool_valid": True, "caption_bank_sha256": "captions",
                "eligible_pool_sha256": "pool", "target_claim_limit_k": 1,
                "maximum_targeted_call_budget": 2, "base_call_budget": 8,
                "tavci_candidate_extra_call_budget": 3, "enhancement_extra_call_budget": 4,
                "original_evidence_context_sha256": "context", "eligible_claims": [
                    {"claim_id": "e_target"}, {"claim_id": "f_target"}],
                "selected_claims": [{"claim_id": claim}]}})
    scored = score_target_selection(annotations, predictions, bootstrap_iterations=20)
    assert scored["per_image"]["one"]["E"]["primary_score_status"] == "complete"
    assert scored["per_image"]["one"]["F"]["primary_score_status"] == "incomplete"
    assert scored["paired_comparisons"]["E_vs_F"]["unsupported_claim_yield_at_k"]["images"] == 0


def test_selector_score_rejects_duplicate_selected_or_eligible_claim_ids():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "supported"}]
    duplicate_selected = [{"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c1"}, {"claim_id": "c1"}],
        "eligible_claims": [{"claim_id": "c1"}], "target_claim_limit_k": 2}}]
    with pytest.raises(ValueError, match="duplicate selected target claim_id"):
        score_target_selection(annotations, duplicate_selected)

    duplicate_pool = [{"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c1"}],
        "eligible_claims": [{"claim_id": "c1"}, {"claim_id": "c1"}], "target_claim_limit_k": 1}}]
    with pytest.raises(ValueError, match="duplicate eligible-pool claim_id"):
        score_target_selection(annotations, duplicate_pool)


def test_selector_score_rejects_selected_claim_outside_frozen_pool():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "supported"},
                   {"image_id": "one", "claim_id": "c2", "truth": "contradicted_unsupported"}]
    predictions = [{"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c2"}],
        "eligible_claims": [{"claim_id": "c1"}], "target_claim_limit_k": 1}}]
    with pytest.raises(ValueError, match="outside the frozen eligible pool"):
        score_target_selection(annotations, predictions)


def test_selector_score_rejects_missing_frozen_pool_for_selected_targets():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "supported"}]
    predictions = [{"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c1"}], "eligible_claims": [],
        "target_claim_limit_k": 1}}]
    with pytest.raises(ValueError, match="frozen eligible pool is missing"):
        score_target_selection(annotations, predictions)


def test_primary_yield_does_not_shrink_k_when_selector_returns_too_few_targets():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "contradicted_unsupported"}]
    predictions = [{"image_id": "one", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c1"}], "eligible_claims": [{"claim_id": "c1"}, {"claim_id": "c2"}],
        "target_claim_limit_k": 2}}]
    row = score_target_selection(annotations, predictions)["per_image"]["one"]["E"]
    assert row["primary_denominator_k"] == 2
    assert row["selected_count_matches_k"] is False
    assert row["missing_selected_slots"] == 1
    assert row["primary_score_status"] == "incomplete"
    assert row["unsupported_claim_yield_at_k"] is None


def test_legacy_result_without_recorded_k_labels_its_selected_slot_denominator():
    annotations = [{"image_id": "legacy", "claim_id": "c1", "truth": "contradicted_unsupported"}]
    prediction = {"image_id": "legacy", "condition": "E", "target_selection": {
        "selected_claims": [{"claim_id": "c1"}], "eligible_claims": [{"claim_id": "c1"}]}}
    row = score_target_selection(annotations, [prediction])["per_image"]["legacy"]["E"]
    assert row["unsupported_claim_yield_at_k"] == 1.0
    assert row["primary_denominator_k"] == 1
    assert row["primary_denominator_source"] == "legacy_selected_claim_count_no_k_metadata"


def test_selector_score_rejects_multiple_final_annotation_rows_for_same_claim():
    annotations = [{"image_id": "one", "claim_id": "c1", "truth": "supported"},
                   {"image_id": "one", "claim_id": "c1", "truth": "contradicted_unsupported"}]
    with pytest.raises(ValueError, match="duplicate final annotation"):
        score_target_selection(annotations, [])


def test_prospective_scorer_binds_current_protocol_hashes_and_frozen_analysis_settings():
    from src.tavci_evaluation import validate_records
    from src.tavci_protocol import PROVENANCE_FIELDS, load_protocol_provenance
    current=load_protocol_provenance()
    identity={key:current[key] for key in PROVENANCE_FIELDS}
    annotation={"image_id":"prospective","claim_id":"c1","truth":"supported",
        "run_hash":"a"*64,"run_uuid":"11111111-1111-4111-8111-111111111111",
        "freeze_id":"tavci-freeze-v2-"+"b"*16,"freeze_sha256":"b"*64,**identity}
    prediction={"image_id":"prospective","condition":"E","claims":[],
        "run_hash":annotation["run_hash"],"run_uuid":annotation["run_uuid"],**identity,
        "target_selection":{**identity}}
    validate_records([annotation],[prediction],require_protocol_provenance=True)
    stale=dict(annotation); stale["annotation_guide_sha256"]="0"*64
    stale_prediction={**prediction,"annotation_guide_sha256":"0"*64,
        "target_selection":{**identity,"annotation_guide_sha256":"0"*64}}
    with pytest.raises(ValueError,match="stale"):
        validate_records([stale],[stale_prediction],require_protocol_provenance=True)
    mixed_freeze={**annotation,"claim_id":"c2","freeze_id":"tavci-freeze-v2-"+"c"*16,"freeze_sha256":"c"*64}
    with pytest.raises(ValueError,match="mix freeze identities"):
        validate_records([annotation,mixed_freeze],[prediction],require_protocol_provenance=True)
    with pytest.raises(ValueError,match="versioned analysis plan"):
        score_target_selection([],[],bootstrap_iterations=10,bootstrap_seed=17,require_protocol_provenance=True)
    with pytest.raises(ValueError,match="versioned analysis plan"):
        score_target_selection([],[],bootstrap_iterations=2000,bootstrap_seed=18,require_protocol_provenance=True)
