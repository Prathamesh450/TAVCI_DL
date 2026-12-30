"""Regression checks for Phase 20 machine-summary image identity semantics."""
import json
from pathlib import Path


def test_phase20_1_summary_separates_pixel_and_canonical_identity_hashes():
    summary_path = (Path(__file__).parents[1] / "research" / "phase_reports" / "phase20" /
                    "TAVCI_PHASE20_MACHINE_RUN_SUMMARY.json")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    image = summary["input_image"]
    assert summary["schema"] == "tavci-phase20-machine-run-summary-v2"
    assert image["source_image_pixel_sha256"] == "d2815524bbbff5d38a5a4d9e00e128a64dd3ca3f1e57e651404fabed8b53637a"
    assert image["canonical_original_image_identity_sha256"] == "5e963f8799d184c35483c6fa5553f9a5f7ec71918a1b1606743b7af4c6c7cdb4"
    assert image["source_image_pixel_sha256"] != image["canonical_original_image_identity_sha256"]
    assert (image["image_width"], image["image_height"], image["image_color_representation"]) == (1381, 776, "RGB")
    assert image["local_hash_recalculated"] is False
    assert summary["legacy_phase20_schema_v1_input_image"]["expected_original_identity_sha256"] == image["source_image_pixel_sha256"]
