import io
import json
import zipfile

import pytest
from PIL import Image

from src.cloud_jobs import (CloudJobError, build_job_manifest, expected_result_binding,
                            make_job_archive, make_result_archive, read_job_archive,
                            validate_result_archive, validate_result_payload)
from src.execution import detect_runtime_environment, require_remote_consent, selected_execution_target


def _sample():
    out = io.BytesIO()
    Image.new("RGB", (16, 12), (120, 80, 40)).save(out, format="PNG")
    return out.getvalue()


def _manifest():
    return build_job_manifest([("photo.png", _sample())], model_key="qwen2.5-vl-3b",
                              quantization="4bit", cloud_upload_confirmed=True)[0]


def _failed_result(manifest):
    g = manifest["generator"]
    v = manifest["verifier"]
    binding = expected_result_binding(manifest)
    item = manifest["images"][0]
    return {
        "schema_version": "1.0", "execution_target": "kaggle_batch", **binding,
        "status": "failed", "started_at_utc": "2026-11-14T00:00:00+00:00",
        "finished_at_utc": "2026-11-14T00:00:01+00:00", "runtime": {},
        "image_results": [{
            "image_id": item["image_id"], "image_sha256": item["sha256"], "status": "failed",
            "real_inference": False,
            "model_provenance": {"model_key": g["model_key"], "model_id": g["model_id"],
                "requested_revision": g["revision"], "quantization_requested": g["quantization"],
                "verifier_key": v["model_key"], "verifier_revision_requested": v["revision"],
                "resolved_revision": None, "load_info": None, "verifier_load_info": None},
            "timings": {}, "memory": None, "error": "preflight refused", "result": None,
        }]
    }


def test_job_requires_explicit_consent_and_exact_catalog_model():
    with pytest.raises(CloudJobError, match="consent"):
        build_job_manifest([("x.png", _sample())], model_key="smolvlm", quantization="none",
                           cloud_upload_confirmed=False)
    with pytest.raises(CloudJobError, match="unsupported generator"):
        build_job_manifest([("x.png", _sample())], model_key="not-a-model", quantization="none",
                           cloud_upload_confirmed=True)


def test_job_round_trip_has_no_local_filename_and_checks_image_hash():
    manifest, images = build_job_manifest([("C:/private/family.png", _sample())],
        model_key="qwen2.5-vl-3b", quantization="4bit", cloud_upload_confirmed=True)
    bundle = make_job_archive(manifest, images)
    reread, payloads = read_job_archive(bundle)
    assert reread == manifest
    assert len(payloads) == 1
    assert "family" not in json.dumps(manifest)
    assert manifest["generator"]["revision"] == "66285546d2b821cf421d4f5eb2576359d3770cd3"
    path = manifest["images"][0]["archive_path"]
    with pytest.raises(CloudJobError, match="hash mismatch"):
        read_job_archive(make_job_archive(manifest, {path: _sample() + b"tampered"}))


def test_manifest_rejects_revision_drift_and_untrusted_extra_fields():
    manifest = _manifest()
    changed = json.loads(json.dumps(manifest))
    changed["generator"]["revision"] = "0" * 40
    from src.cloud_jobs import validate_job_manifest
    with pytest.raises(CloudJobError, match="revision"):
        validate_job_manifest(changed)
    changed = json.loads(json.dumps(manifest))
    changed["execute"] = "arbitrary code"
    with pytest.raises(CloudJobError, match="unexpected"):
        validate_job_manifest(changed)


def test_result_archive_binds_job_image_and_model_provenance():
    manifest = _manifest()
    result = _failed_result(manifest)
    bundle = make_job_archive(manifest, {manifest["images"][0]["archive_path"]: _sample()})
    returned = make_result_archive(manifest, result)
    assert validate_result_archive(bundle, returned) == result
    bad = json.loads(json.dumps(result))
    bad["image_results"][0]["image_sha256"] = "0" * 64
    with pytest.raises(CloudJobError, match="image hash"):
        validate_result_payload(manifest, bad)
    bad = json.loads(json.dumps(result))
    bad["image_results"][0]["model_provenance"]["requested_revision"] = "1" * 40
    with pytest.raises(CloudJobError, match="provenance"):
        validate_result_payload(manifest, bad)


def test_success_result_must_prove_real_inference_at_pinned_revision():
    manifest = _manifest()
    result = _failed_result(manifest)
    result["status"] = "completed"
    row = result["image_results"][0]
    row["status"] = "completed"
    row["real_inference"] = True
    row["model_provenance"]["resolved_revision"] = "0" * 40
    with pytest.raises(CloudJobError, match="resolved revision"):
        validate_result_payload(manifest, result)


def test_zip_traversal_is_rejected():
    manifest, files = build_job_manifest([("x.png", _sample())], model_key="smolvlm",
                                         quantization="none", cloud_upload_confirmed=True)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("../escape.png", b"x")
        for name, data in files.items():
            zf.writestr(name, data)
    with pytest.raises(CloudJobError, match="unsafe"):
        read_job_archive(out.getvalue())


@pytest.mark.parametrize("env,system,cuda,expected", [
    ({"KAGGLE_KERNEL_RUN_TYPE": "Interactive"}, "Linux", True, "kaggle"),
    ({"LIGHTNING_STUDIO_NAME": "tavci"}, "Linux", False, "lightning_cpu"),
    ({}, "Windows", False, "local_windows"),
    ({}, "Linux", False, "local_unix"),
])
def test_portable_runtime_detection(env, system, cuda, expected):
    assert detect_runtime_environment(env, system, cuda).name == expected


def test_remote_target_defaults_local_and_requires_consent():
    assert selected_execution_target({}) == "local"
    assert selected_execution_target({"EAIC_EXECUTION_TARGET": "kaggle_batch"}) == "kaggle_batch"
    with pytest.raises(ValueError):
        selected_execution_target({"EAIC_EXECUTION_TARGET": "unknown"})
    with pytest.raises(PermissionError):
        require_remote_consent("kaggle_batch", False)
    require_remote_consent("kaggle_batch", True)
