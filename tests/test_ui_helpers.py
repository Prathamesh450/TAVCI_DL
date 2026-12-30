import json

import numpy as np
from PIL import Image

from src.claim_verifier import ClaimVerifier, InspectionContext
from src.ui_helpers import claim_boxes, claims_dataframe, demo_toolbox, draw_boxes, evidence_dataframe, models_dataframe, sample_image_bytes
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
from src.ui_helpers import claims_csv, result_json, validate_claims_csv
from src.vision_types import BBox


def test_draw_boxes_only_draws_given_boxes_and_keeps_size():
    im = Image.new("RGB", (100, 80), "white")
    out = draw_boxes(im, [(BBox(10, 10, 50, 50), "x", (255, 0, 0))])
    assert out.size == im.size and np.asarray(out)[10, 20].tolist() == [255, 0, 0]
    assert np.array_equal(np.asarray(draw_boxes(im, [])), np.asarray(im))


def test_demo_pipeline_and_exports_roundtrip():
    import io
    im = Image.open(io.BytesIO(sample_image_bytes())).convert("RGB")
    r = UnderstandingPipeline(demo_toolbox(), UnderstandingConfig(mode="fast")).run(im)
    serialized = json.loads(result_json(r))
    assert r.simulated and serialized["simulated"] is True
    assert serialized["tavci"]["claim_extraction_debug"]
    assert claims_csv(r).splitlines()[0].startswith("candidate,transformation,view_id")
    df = models_dataframe(r.models)
    assert df["SIMULATED"].all()
    ch = r.candidates[r.selected]
    if ch.verdicts:
        assert len(claims_dataframe(ch.verdicts)) == len(ch.verdicts)
        evidence_dataframe(ch.verdicts[0])
        assert claim_boxes(ch.verdicts) == [] or all(isinstance(b[0], BBox) for b in claim_boxes(ch.verdicts))


def test_claim_export_reconciles_with_all_tavci_views():
    import io
    im = Image.open(io.BytesIO(sample_image_bytes())).convert("RGB")
    result = UnderstandingPipeline(demo_toolbox(), UnderstandingConfig(
        mode="fast", enable_tavci=True, tavci_transformations=("gamma", "denoised"), tavci_use_grounder=False
    )).run(im)
    report = json.loads(result_json(result))["tavci"]
    exported = list(__import__("csv").DictReader(claims_csv(result).splitlines()))
    expected_views = {row["view"] for row in report["claims"]}
    assert expected_views <= {row["candidate"] for row in exported}
    assert all(row["view_id"] == f"{row['candidate']}:global" for row in exported
               if row["source_type"] == "global_candidate_caption")
    assert validate_claims_csv(result)["valid"]


def test_development_reconstruction_is_opt_in_and_keeps_json_csv_provenance():
    import csv
    import io
    from src.development_caption import RECONSTRUCTION_POLICY

    image = Image.open(io.BytesIO(sample_image_bytes())).convert("RGB")
    toolbox = demo_toolbox()
    toolbox.verifier = toolbox.generator
    toolbox.verification_strategy = "self"
    toolbox.verification_prompt_version = "test-prompt-v1"
    result = UnderstandingPipeline(toolbox, UnderstandingConfig(
        mode="fast", verification_strategy="self", development_caption_reconstruction=True
    )).run(image)
    serialized = json.loads(result_json(result))
    assert serialized["caption_reconstruction"]["policy_id"] == RECONSTRUCTION_POLICY
    assert serialized["caption_reconstruction"]["model_assisted"] is False
    assert serialized["caption_reconstruction"]["human_verified"] is False
    assert serialized["caption_reconstruction"]["original_caption_preserved"] == result.candidates["original"].caption
    assert serialized["caption_reconstruction"]["provenance"]["verification_strategy"] == "self"
    assert result.experiment_config["caption_reconstruction"]["enabled"] is True
    exported_reader = csv.DictReader(claims_csv(result).splitlines())
    exported = list(exported_reader)
    assert {"reconstruction_decision", "reconstruction_policy_id", "reconstruction_independence",
            "source_caption_id", "source_quote", "source_span_start", "source_span_end",
            "entity_type", "quantifier", "ambiguity_status", "analysis_run_id",
            "source_fingerprint_sha256", "extractor_id", "reconstruction_execution_status",
            "target_inspection_records"} <= set(exported_reader.fieldnames or [])
    claim = next((claim for outcome in result.candidates.values() for claim in outcome.claims), None)
    if claim is not None:
        result.execution_provenance.update({
            "analysis_run_id": "0c728a75-c55e-4f6d-b25a-4aa46fb6e223",
            "analysis_input_signature": "opaque-test-signature",
            "source_fingerprint": {"fingerprint": "f" * 64},
            "extractor_id": "tavci-structured-caption-claims-v2",
            "verification_strategy": "self", "reconstruction_enabled": True,
            "reconstruction_execution_status": "reconstructed",
            "generator_identity": {"model_id": "local-qwen-test"},
            "verifier_identity": {"model_id": "local-qwen-test"},
        })
        result.tavci["targeted_inspections"] = [{
            "claim_id": claim.record_id, "assertion_key": claim.assertion_key,
            "condition_id": "E", "inspection_status": "completed", "machine_verdict": "supported",
            "inspection_operation": {
                "operation_id": "operation-fixture", "evidence_provenance_id": "evidence-fixture",
                "model_id": "local-qwen-test", "independent": False, "evidence_view": "original",
                "image_sha256": "a" * 64, "original_image_identity_sha256": "b" * 64,
                "original_image_context_id": "context-fixture", "run_uuid": result.execution_provenance["analysis_run_id"],
                "verification_result": {"visible_evidence": "fixture-visible detail"},
            },
            "verdict": {"evidence": [{"family": "qwen", "kind": "targeted_original_image_inspection",
                                         "independent": False, "view": "original"}]},
        }]
        result.caption_reconstruction["content_plan"] = {"retained": [{
            "assertion_key": claim.assertion_key, "decision": "retain",
            "independence": "not_independent_self_assessment"}]}
        decision_rows = list(csv.DictReader(claims_csv(result).splitlines()))
        matching = next(row for row in decision_rows if row["canonical_claim_id"] == claim.assertion_key)
        assert matching["reconstruction_decision"] == "retain"
        assert matching["reconstruction_independence"] == "not_independent_self_assessment"
        assert matching["analysis_run_id"] == "0c728a75-c55e-4f6d-b25a-4aa46fb6e223"
        assert matching["extractor_id"] == "tavci-structured-caption-claims-v2"
        target_records = json.loads(matching["target_inspection_records"])
        assert target_records[0]["operation_id"] == "operation-fixture"
        assert target_records[0]["original_image_identity_sha256"] == "b" * 64
        assert target_records[0]["visible_evidence"] == "fixture-visible detail"
    assert validate_claims_csv(result)["valid"]
