from __future__ import annotations

import copy
import hashlib
import json

import pytest

from src.llama_projector_execution_attestation_v1 import (
    EVENT_PREFIX,
    INSTRUMENTATION_ID,
    PROPOSED_PROFILE_ID,
    SOURCE_REVISION,
    ProjectorAttestationError,
    _validate_source_event_sequence,
    validate_active_projector_attestation,
    _read_snapshotted_bytes,
)


def _sha(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _expected() -> dict:
    return {
        "profile_id": PROPOSED_PROFILE_ID,
        "process_id": 4242,
        "launch_id": "phase24-test-launch-001",
        "model_load_id": "phase24-test-load-001",
        "model_sha256": _sha("model"),
        "projector_sha256": _sha("projector"),
        "model_alias": "tavci-qwen2.5-vl-3b",
        "cuda_backend_name": "CUDA0",
        "cuda_device_name": "NVIDIA RTX 4060 Laptop GPU",
        "executable_sha256": _sha("instrumented-exe"),
        "mtmd_sha256": _sha("instrumented-mtmd"),
    }


def _base_events() -> list[dict]:
    exp = _expected()
    common = {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "instrumentation_id": INSTRUMENTATION_ID,
        "profile_id": exp["profile_id"],
        "process_id": exp["process_id"],
        "launch_id": exp["launch_id"],
        "model_load_id": exp["model_load_id"],
        "model_sha256": exp["model_sha256"],
        "projector_sha256": exp["projector_sha256"],
        "model_alias": exp["model_alias"],
    }
    nodes = [
        {"node_index": 0, "op": "MUL_MAT", "backend_name": "CUDA0",
         "device_type": "GPU", "device_name": exp["cuda_device_name"], "is_view": False},
        {"node_index": 1, "op": "SOFT_MAX", "backend_name": "CUDA0",
         "device_type": "GPU", "device_name": exp["cuda_device_name"], "is_view": False},
    ]
    assignment_hash = hashlib.sha256(json.dumps(nodes, separators=(",", ":")).encode()).hexdigest()
    return [
        {**common, "sequence": 1, "event_type": "projector_load", "status": "loaded",
         "projector_type": "QWEN25VL", "requested_gpu": True,
         "selected_device_name": exp["cuda_device_name"], "selected_device_type": "GPU"},
        {**common, "sequence": 2, "event_type": "projector_tensor_placement", "status": "allocated",
         "backend_name": "CUDA0", "device_type": "GPU", "device_name": exp["cuda_device_name"],
         "tensor_count": 44, "weight_bytes": 188000000},
        {**common, "sequence": 3, "event_type": "projector_graph_assignment", "status": "assigned",
         "graph_id": "phase24-test-load-001-graph-1", "nodes": nodes, "operation_count": len(nodes),
         "assignment_sha256": assignment_hash},
        {**common, "sequence": 4, "event_type": "projector_graph_execution", "status": "success",
         "graph_id": "phase24-test-load-001-graph-1", "synchronized": True,
         "scheduler_status": "GGML_STATUS_SUCCESS", "operation_count": len(nodes),
         "assignment_sha256": assignment_hash},
    ]


def test_source_matched_event_sequence_is_accepted_as_synthetic_parser_fixture():
    result = _validate_source_event_sequence(_base_events(), _expected())
    assert result["status"] == "source_event_sequence_valid_synthetic_or_unapproved"
    assert result["graph_execution_count"] == 1


@pytest.mark.parametrize("remove_type", [
    "projector_load", "projector_tensor_placement", "projector_graph_assignment", "projector_graph_execution",
])
def test_missing_required_event_is_rejected(remove_type):
    events = [event for event in _base_events() if event["event_type"] != remove_type]
    with pytest.raises(ProjectorAttestationError):
        _validate_source_event_sequence(events, _expected())


def test_unknown_schema_is_rejected():
    events = _base_events()
    events[0]["schema_version"] = 2
    with pytest.raises(ProjectorAttestationError, match="schema"):
        _validate_source_event_sequence(events, _expected())


def test_incorrect_instrumentation_profile_is_rejected():
    events = _base_events()
    events[0]["profile_id"] = "llama-b12387-a956a852c"
    with pytest.raises(ProjectorAttestationError, match="profile"):
        _validate_source_event_sequence(events, _expected())


@pytest.mark.parametrize(("event_field", "expected_field", "value"), [
    ("process_id", "process_id", 9001),
    ("launch_id", "launch_id", "stale-launch"),
    ("model_load_id", "model_load_id", "stale-load"),
    ("model_sha256", "model_sha256", _sha("other-model")),
    ("projector_sha256", "projector_sha256", _sha("other-projector")),
])
def test_mismatched_process_or_model_identity_is_rejected(event_field, expected_field, value):
    events = _base_events()
    events[2][event_field] = value
    with pytest.raises(ProjectorAttestationError):
        _validate_source_event_sequence(events, _expected())


def test_duplicate_contradictory_load_event_is_rejected():
    events = _base_events()
    contradictory = copy.deepcopy(events[0])
    contradictory["sequence"] = 5
    contradictory["status"] = "failed"
    events.append(contradictory)
    with pytest.raises(ProjectorAttestationError, match="exactly one"):
        _validate_source_event_sequence(events, _expected())


def test_cpu_backend_assignment_is_rejected():
    events = _base_events()
    events[2]["nodes"][0]["backend_name"] = "CPU"
    events[2]["nodes"][0]["device_type"] = "CPU"
    events[2]["nodes"][0]["device_name"] = "CPU"
    events[2]["assignment_sha256"] = hashlib.sha256(json.dumps(events[2]["nodes"], separators=(",", ":")).encode()).hexdigest()
    events[3]["assignment_sha256"] = events[2]["assignment_sha256"]
    with pytest.raises(ProjectorAttestationError, match="CPU fallback"):
        _validate_source_event_sequence(events, _expected())


def test_mixed_unknown_backend_is_rejected():
    events = _base_events()
    events[2]["nodes"][1]["backend_name"] = "unknown"
    events[2]["nodes"][1]["device_type"] = "UNKNOWN"
    events[2]["assignment_sha256"] = hashlib.sha256(json.dumps(events[2]["nodes"], separators=(",", ":")).encode()).hexdigest()
    events[3]["assignment_sha256"] = events[2]["assignment_sha256"]
    with pytest.raises(ProjectorAttestationError, match="CPU fallback"):
        _validate_source_event_sequence(events, _expected())


def test_gpu_allocation_without_execution_is_rejected():
    events = _base_events()[:2]
    with pytest.raises(ProjectorAttestationError, match="graph assignment"):
        _validate_source_event_sequence(events, _expected())


def test_graph_assignment_without_observed_execution_is_rejected():
    events = _base_events()[:-1]
    with pytest.raises(ProjectorAttestationError, match="execution result"):
        _validate_source_event_sequence(events, _expected())


def test_failed_or_unsynchronized_execution_is_rejected():
    events = _base_events()
    events[3]["synchronized"] = False
    with pytest.raises(ProjectorAttestationError, match="did not complete"):
        _validate_source_event_sequence(events, _expected())


@pytest.mark.parametrize("op", ["GGML_OP_NONE", "GGML_OP_RESHAPE", "GGML_OP_VIEW", "GGML_OP_PERMUTE", "GGML_OP_TRANSPOSE"])
def test_non_computational_graph_nodes_are_rejected(op):
    events = _base_events()
    events[2]["nodes"][0]["op"] = op
    digest = hashlib.sha256(json.dumps(events[2]["nodes"], separators=(",", ":")).encode()).hexdigest()
    events[2]["assignment_sha256"] = digest
    events[3]["assignment_sha256"] = digest
    with pytest.raises(ProjectorAttestationError, match="non-computational"):
        _validate_source_event_sequence(events, _expected())


def test_incomplete_operation_records_are_rejected():
    events = _base_events()
    events[2]["nodes"] = []
    with pytest.raises(ProjectorAttestationError, match="incomplete"):
        _validate_source_event_sequence(events, _expected())


def test_appended_unrelated_structured_success_record_is_rejected():
    events = _base_events()
    extra = copy.deepcopy(events[-1])
    extra.update(sequence=5, event_type="caption_generation_success", status="success")
    events.append(extra)
    with pytest.raises(ProjectorAttestationError, match="unknown or unrelated"):
        _validate_source_event_sequence(events, _expected())


def test_assignment_digest_mismatch_is_rejected():
    events = _base_events()
    events[3]["assignment_sha256"] = _sha("different graph")
    with pytest.raises(ProjectorAttestationError, match="does not bind"):
        _validate_source_event_sequence(events, _expected())


def test_uninstrumented_build_never_passes_active_public_gate(tmp_path):
    log = tmp_path / "runtime.jsonl"
    log.write_bytes(EVENT_PREFIX + json.dumps(_base_events()[0]).encode() + b"\n")
    snapshot = {"size_bytes": log.stat().st_size, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    with pytest.raises(ProjectorAttestationError, match="no independently reviewed"):
        validate_active_projector_attestation(log, snapshot, _expected())


def test_changed_event_log_snapshot_is_rejected_by_public_gate(tmp_path):
    log = tmp_path / "runtime.jsonl"
    log.write_bytes(b"startup ok\n")
    snapshot = {"size_bytes": log.stat().st_size, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    log.write_bytes(log.read_bytes() + b"TAVCI_PROJECTOR_ATTESTATION_V1 {\"status\":\"success\"}\n")
    with pytest.raises(ProjectorAttestationError, match="no independently reviewed"):
        validate_active_projector_attestation(log, snapshot, _expected())


def test_event_log_snapshot_mismatch_is_rejected(tmp_path):
    log = tmp_path / "events.jsonl"
    log.write_bytes(b"immutable snapshot\n")
    snapshot = {"size_bytes": log.stat().st_size, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    log.write_bytes(log.read_bytes() + b"later event\n")
    with pytest.raises(ProjectorAttestationError, match="size differs"):
        _read_snapshotted_bytes(log, snapshot)


@pytest.mark.parametrize(("field", "value"), [("selected_device_type", "CPU"), ("selected_device_name", "other GPU")])
def test_projector_loader_selected_device_mismatch_is_rejected(field, value):
    events = _base_events()
    events[0][field] = value
    with pytest.raises(ProjectorAttestationError, match="loader did not select"):
        _validate_source_event_sequence(events, _expected())


def test_current_uninstrumented_release_fingerprint_cannot_be_approved_by_cuda_or_layer_evidence(tmp_path):
    log = tmp_path / "runtime.jsonl"
    # Even a success-looking record cannot register or impersonate the patched build.
    log.write_text("CUDA initialized; offloaded 99/99 model layers; mmproj loaded\n", encoding="utf-8")
    snapshot = {"size_bytes": log.stat().st_size, "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
    expected = _expected()
    expected["profile_id"] = "b12387-a956a852c"
    expected["executable_sha256"] = "1c7872a83a1dc2db2334734b15a38540e3a0279e16093d4fb0ef37d40939e387"
    expected["mtmd_sha256"] = "c60207475143fc72e2eb0d7a87757fb86906a8f1ba0fc5e94d4cf85645683f76"
    with pytest.raises(ProjectorAttestationError, match="no independently reviewed"):
        validate_active_projector_attestation(log, snapshot, expected)
