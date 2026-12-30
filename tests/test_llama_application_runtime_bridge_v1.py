from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from src.llama_application_runtime_bridge_v1 import (
    APP_RUNTIME_SCHEMA, load_approval_registry, load_identity_config,
    runtime_fingerprint, validate_runtime_record,
)


@pytest.fixture
def inputs():
    identity_cfg = load_identity_config()
    identity = copy.deepcopy(identity_cfg["identity"])
    identity.update(pid=4455, process_create_time_epoch=1234.5)
    identity["dlls"] = [{"name": row["name"], "sha256": row["sha256"], "loaded": row["must_be_loaded"]}
                        for row in identity["dlls"]]
    record = {
        "schema": APP_RUNTIME_SCHEMA, "synthetic": False, "capture_status": "accepted",
        "source_receipt_classification": "DIAGNOSTIC_RUNTIME_EVIDENCE_ACCEPTED",
        "source_receipt_accepted": True, "source_receipt_sha256": "a" * 64,
        "identity": identity,
        "process": {"running": True, "owned_by_application": True},
        "endpoint": {"host": "127.0.0.1", "port": 8093, "health_ok": True,
                     "served_alias": "tavci-qwen2.5-vl-3b"},
        "cuda": {"initialized": True, "device_count": 1},
        "model_layer_placement": {"requested_gpu_layers": 99, "actual_gpu_layers": 37,
                                  "total_model_layers": 37},
        "projector": {"loaded": True, "device": "CUDA0", "graph_assignment": "assigned",
                      "graph_execution": "success", "synchronized": True, "operation_count": 850,
                      "assignment_digest": "b" * 64, "execution_digest": "b" * 64},
        "resources": {"host_ram_available_gib": 4.5, "gpu_vram_free_gib": 4.0,
                       "windows_ram_reserve_gib": 3.0},
        "verification_strategy": "self",
        "source_diagnostic": {"evidence_path": r"C:\evidence.json", "evidence_sha256": "d" * 64,
                              "receipt_path": r"C:\receipt.json", "receipt_sha256": "a" * 64,
                              "launch_id": "test-launch"},
        "_bridge_source_validation": {"accepted": True, "classification": "DIAGNOSTIC_RUNTIME_EVIDENCE_ACCEPTED",
                                      "evidence_sha256": "d" * 64, "receipt_sha256": "a" * 64,
                                      "launch_id": "test-launch"},
    }
    executable_path = r"C:\pinned\candidate\llama-server.exe"
    live = {
        "endpoint_health": True, "served_alias": "tavci-qwen2.5-vl-3b", "host": "127.0.0.1", "port": 8093,
        "process": {"running": True, "owned_by_application": True, "pid": 4455,
                    "process_create_time_epoch": 1234.5, "executable_path": executable_path,
                    "executable_sha256": identity_cfg["identity"]["executable_sha256"]},
        "listener": {"pid": 4455, "process_create_time_epoch": 1234.5, "executable_path": executable_path},
        "expected_executable_path": executable_path,
    }
    resources = {"host_ram_available_gib": 4.5, "gpu_vram_free_gib": 4.0,
                 "windows_ram_reserve_gib": 3.0}
    approvals = {"schema": "tavci-qwen-research-approvals-v1", "approvals": []}
    return identity_cfg, record, live, resources, approvals


@pytest.mark.parametrize("mode", ["engineering_preview", "official_research"])
def test_pinned_runtime_37_of_37_is_valid_without_comparing_to_requested_99(inputs, mode):
    cfg, record, live, resources, approvals = inputs
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=True,
                                     mode=mode, identity_config=cfg, approval_registry=approvals)
    if mode == "engineering_preview":
        assert result["ready"] is True
    else:
        assert result["ready"] is False
        assert "exact runtime fingerprint has no explicit research approval" in result["blockers"]


def test_official_research_requires_exact_explicit_approval(inputs):
    cfg, record, live, resources, _ = inputs
    fingerprint = runtime_fingerprint(record["identity"])
    approvals = {"schema": "tavci-qwen-research-approvals-v1", "approvals": [{
        "fingerprint_sha256": fingerprint, "approval_id": "review-25", "reviewer": "independent reviewer",
        "approved_at_utc": "2026-11-25T12:00:00Z"}]}
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=True,
                                     mode="official_research", identity_config=cfg, approval_registry=approvals)
    assert result["ready"] is True
    assert result["approval"]["approval_id"] == "review-25"


@pytest.mark.parametrize("mutation,expected", [
    (lambda r,l: r.update(source_receipt_accepted=False), "accepted live CUDA/projector diagnostic receipt is required"),
    (lambda r,l: r.update(synthetic=True), "synthetic runtime evidence cannot establish readiness"),
    (lambda r,l: r["identity"].update(executable_sha256="0"*64), "executable sha256 does not match"),
    (lambda r,l: r["identity"].update(model_sha256="0"*64), "model sha256 does not match"),
    (lambda r,l: r["identity"].update(projector_sha256="0"*64), "projector sha256 does not match"),
    (lambda r,l: r["identity"]["dlls"][0].update(sha256="0"*64), "DLL identity mismatch"),
    (lambda r,l: r["cuda"].update(initialized=False), "authentic CUDA initialization evidence is missing"),
    (lambda r,l: r["cuda"].update(device_count=0), "authentic CUDA initialization evidence is missing"),
    (lambda r,l: r["model_layer_placement"].update(actual_gpu_layers=36), "full actual model-layer GPU placement is not confirmed"),
    (lambda r,l: r["projector"].update(device="CPU"), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["projector"].update(graph_assignment="not assigned"), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["projector"].update(graph_execution="failed"), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["projector"].update(synchronized=False), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["projector"].update(operation_count=0), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["projector"].update(execution_digest="c"*64), "synchronized CUDA projector execution is missing"),
    (lambda r,l: r["identity"]["dlls"][0].update(loaded=False), "required CUDA/runtime DLL is not mapped"),
    (lambda r,l: r["endpoint"].update(port=8091), "runtime record endpoint does not match"),
    (lambda r,l: r["resources"].update(host_ram_available_gib=3.99), "recorded runtime RAM measurement"),
    (lambda r,l: r["resources"].update(gpu_vram_free_gib=1.99), "recorded runtime VRAM measurement"),
    (lambda r,l: l.update(port=8091), "dedicated configured loopback endpoint"),
    (lambda r,l: l["process"].update(owned_by_application=False), "not live and owned by this application"),
    (lambda r,l: l["listener"].update(executable_path=r"C:\\other\\llama-server.exe"), "process and listener identities do not match"),
])
def test_runtime_gate_fails_closed_for_identity_and_execution_failures(inputs, mutation, expected):
    cfg, record, live, resources, approvals = copy.deepcopy(inputs)
    mutation(record, live)
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=True,
                                     mode="engineering_preview", identity_config=cfg, approval_registry=approvals)
    assert result["ready"] is False
    assert any(expected in reason for reason in result["blockers"])


@pytest.mark.parametrize("field,value,expected", [
    ("host_ram_available_gib", 4.01, None),
    ("host_ram_available_gib", 4.0, None),
    ("host_ram_available_gib", 3.99, "4 GiB floor"),
    ("gpu_vram_free_gib", 2.01, None),
    ("gpu_vram_free_gib", 2.0, None),
    ("gpu_vram_free_gib", 1.99, "2 GiB floor"),
    ("windows_ram_reserve_gib", 3.01, "3 GiB Windows reserve"),
    ("windows_ram_reserve_gib", 3.0, None),
    ("windows_ram_reserve_gib", 2.99, "3 GiB Windows reserve"),
])
def test_runtime_gate_preserves_resource_floors(inputs, field, value, expected):
    cfg, record, live, resources, approvals = copy.deepcopy(inputs)
    resources[field] = value
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=True,
                                     mode="engineering_preview", identity_config=cfg, approval_registry=approvals)
    if expected is None:
        assert result["ready"] is True
    else:
        assert result["ready"] is False
        assert any(expected in reason for reason in result["blockers"])


def test_runtime_gate_rejects_extra_or_duplicate_dll_evidence(inputs):
    cfg, record, live, resources, approvals = copy.deepcopy(inputs)
    record["identity"]["dlls"].append({"name": "unreviewed.dll", "sha256": "c" * 64, "loaded": True})
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=True,
                                     mode="engineering_preview", identity_config=cfg, approval_registry=approvals)
    assert not result["ready"]
    assert any("live DLL identity inventory is not an exact match" in item for item in result["blockers"])


def test_verification_strategy_gate_does_not_substitute_or_fallback(inputs):
    cfg, record, live, resources, approvals = inputs
    result = validate_runtime_record(record, live=live, resources=resources, verification_ready=False,
                                     mode="official_research", identity_config=cfg, approval_registry=approvals)
    assert "selected self/cross-model verification strategy is not ready" in result["blockers"]


def test_current_record_loader_does_not_scan_historical_receipts(tmp_path):
    from src.llama_application_runtime_bridge_v1 import load_current_app_runtime
    assert load_current_app_runtime(tmp_path / "missing-current-runtime.json") is None


def test_approval_registry_starts_empty_and_is_not_auto_populated():
    assert load_approval_registry()["approvals"] == []


def test_record_matches_versioned_application_bridge_schema(inputs):
    jsonschema = pytest.importorskip("jsonschema")
    from src.llama_application_runtime_bridge_v1 import PROJECT_ROOT
    schema_path = PROJECT_ROOT / "schemas" / "tavci_qwen_application_runtime_bridge_v1.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    cfg, record, *_ = inputs
    stored_record = {key: value for key, value in record.items() if not key.startswith("_bridge_")}
    jsonschema.validate(stored_record, schema)


def test_candidate_identity_matches_schema_and_protected_ram_policy(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    from src.llama_application_runtime_bridge_v1 import (load_identity_config, PROJECT_ROOT)
    schema = json.loads((PROJECT_ROOT / "schemas" / "tavci_qwen_candidate_identity_v1.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    config = load_identity_config()
    jsonschema.validate(config, schema)
    config["memory_policy"]["runtime_available_ram_gib"] = 3.0
    with pytest.raises(ValueError, match="memory policy"):
        path = tmp_path / "invalid_candidate_identity.json"
        path.write_text(json.dumps(config), encoding="utf-8")
        load_identity_config(path)


@pytest.mark.parametrize("port", [8091, 8092])
def test_identity_config_rejects_protected_ports(tmp_path, port):
    from src.llama_application_runtime_bridge_v1 import load_identity_config
    cfg = load_identity_config()
    cfg["endpoint_port"] = port
    path = tmp_path / "identity.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="may not use protected"):
        load_identity_config(path)
