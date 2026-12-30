import json
from pathlib import Path

from scripts.replay_parser_v7_inventory import build_inventory


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def test_offline_parser_v7_inventory_is_deterministic_and_marks_unavailable_inputs(tmp_path):
    manifest = tmp_path / "manifest.jsonl"
    records = tmp_path / "records.jsonl"
    images = [{"image_id": "one", "source_image_id": "source-one"},
              {"image_id": "two", "source_image_id": "source-two"}]
    _write_jsonl(manifest, images)
    _write_jsonl(records, [{"condition": "B", "image_id": "one", "raw_captions": {
        "original": "A red sports car.", "gamma": "A red sports car."}}])

    first = build_inventory(manifest, records, "B")
    second = build_inventory(manifest, records, "B")
    assert first == second
    assert first["parser_version"] == "shallow-grammar-v7-base-category"
    assert first["dataset_manifest_images"] == 2
    assert first["images_with_saved_captions_processed"] == 1
    assert first["caption_views_processed"] == 2
    assert first["total_parser_accepted_assertion_occurrences"] > 0
    assert first["total_distinct_parser_assertions"] < first["total_parser_accepted_assertion_occurrences"]
    assert first["total_experimentally_eligible_assertions"] is None
    assert first["unresolved_or_ambiguous_dependencies"] is None
    assert first["grounding_status"] == "not_run" and first["grounding_failures"] is None
    assert first["claims_with_explicit_entity_identity"] == 0
    assert first["per_image"][1]["caption_status"] == "no_saved_caption_for_image"

