"""Strict parser for the proposed source-instrumented projector evidence v1.

This module is intentionally not wired into the experiment runner. No patched
runtime has been built or independently approved, so the active runtime profile
registry is empty and the public gate always fails closed until that review.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = 1
SOURCE_REVISION = "a956a852c9c8bc1fb07206364838ddef299178c0"
INSTRUMENTATION_ID = "tavci-mmproj-attestation-v1"
PROPOSED_PROFILE_ID = "llama-b12387-a956a852c-tavci-mmproj-attest-v1"
EVENT_PREFIX = b"TAVCI_PROJECTOR_ATTESTATION_V1 "
MAX_EVENT_LOG_BYTES = 16 * 1024 * 1024
# This stays empty until a separately built runtime has been independently
# inspected and its executable plus loaded DLL hashes are approved.
APPROVED_RUNTIME_FINGERPRINTS: frozenset[tuple[str, str, str]] = frozenset()
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class ProjectorAttestationError(ValueError):
    """Evidence is absent, malformed, stale, contradictory, or unapproved."""


def _require_sha(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ProjectorAttestationError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _read_snapshotted_bytes(path: str | Path, snapshot: Mapping[str, Any]) -> bytes:
    p = Path(path)
    if not isinstance(snapshot, Mapping):
        raise ProjectorAttestationError("projector event log snapshot is missing")
    size = snapshot.get("size_bytes")
    digest = snapshot.get("sha256")
    if not isinstance(size, int) or isinstance(size, bool) or not 1 <= size <= MAX_EVENT_LOG_BYTES:
        raise ProjectorAttestationError("projector event log snapshot size is invalid")
    _require_sha(digest, "snapshot sha256")
    try:
        if not p.is_file() or p.stat().st_size != size:
            raise ProjectorAttestationError("projector event log size differs from its snapshot")
        with p.open("rb") as handle:
            data = handle.read(MAX_EVENT_LOG_BYTES + 1)
    except OSError as exc:
        raise ProjectorAttestationError("projector event log snapshot cannot be read") from exc
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ProjectorAttestationError("projector event log does not match its immutable snapshot")
    return data


def _parse_event_lines(data: bytes) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line_number, line in enumerate(data.splitlines(), 1):
        if not line.startswith(EVENT_PREFIX):
            continue
        payload = line[len(EVENT_PREFIX):]
        try:
            event = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProjectorAttestationError(f"malformed structured projector event on line {line_number}") from exc
        if not isinstance(event, dict):
            raise ProjectorAttestationError(f"projector event on line {line_number} is not an object")
        events.append(event)
    if not events:
        raise ProjectorAttestationError("no structured projector attestation events were found")
    return events


def _validate_source_event_sequence(
    events: list[dict[str, Any]], expected: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate synthetic/source-format event records without approving a runtime.

    The event semantics correspond to the proposed source patch: tensor buffer
    placement is separate from per-graph scheduler assignment and synchronized
    successful compute. This function is private by design; it does not enable
    research execution.
    """
    required_expected = (
        "profile_id", "process_id", "launch_id", "model_load_id", "model_sha256",
        "projector_sha256", "model_alias", "cuda_backend_name", "cuda_device_name",
        "executable_sha256", "mtmd_sha256",
    )
    for key in required_expected:
        if key not in expected:
            raise ProjectorAttestationError(f"expected runtime identity is missing {key}")
    if expected["profile_id"] != PROPOSED_PROFILE_ID:
        raise ProjectorAttestationError("expected runtime profile is not the proposed instrumented build profile")
    for key in ("model_sha256", "projector_sha256", "executable_sha256", "mtmd_sha256"):
        _require_sha(expected[key], key)
    if not isinstance(expected["process_id"], int) or isinstance(expected["process_id"], bool) or expected["process_id"] < 1:
        raise ProjectorAttestationError("expected process_id is invalid")
    for key in ("launch_id", "model_load_id", "model_alias", "cuda_device_name"):
        if not isinstance(expected[key], str) or not expected[key]:
            raise ProjectorAttestationError(f"expected runtime identity {key} is empty")
    if expected["cuda_backend_name"] != "CUDA0":
        raise ProjectorAttestationError("expected CUDA backend must be the configured CUDA0 device")

    previous_sequence = 0
    for event in events:
        if (not isinstance(event.get("schema_version"), int) or isinstance(event.get("schema_version"), bool)
                or event.get("schema_version") != SCHEMA_VERSION):
            raise ProjectorAttestationError("unknown projector evidence schema version")
        if event.get("source_revision") != SOURCE_REVISION or event.get("instrumentation_id") != INSTRUMENTATION_ID:
            raise ProjectorAttestationError("projector event source or instrumentation identity is incorrect")
        if event.get("profile_id") != expected["profile_id"]:
            raise ProjectorAttestationError("projector event profile identity does not match the expected runtime")
        for key in ("process_id", "launch_id", "model_load_id", "model_sha256", "projector_sha256", "model_alias"):
            if event.get(key) != expected[key]:
                raise ProjectorAttestationError(f"projector event {key} does not match the current runtime identity")
        sequence = event.get("sequence")
        if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence <= previous_sequence:
            raise ProjectorAttestationError("projector event sequence is missing, duplicated, or out of order")
        previous_sequence = sequence

    by_type: dict[str, list[dict[str, Any]]] = {}
    envelope = {"schema_version", "source_revision", "instrumentation_id", "profile_id", "process_id",
                "launch_id", "model_load_id", "model_sha256", "projector_sha256", "model_alias",
                "sequence", "event_type"}
    event_keys = {
        "projector_load": {"status", "projector_type", "requested_gpu", "selected_device_name", "selected_device_type"},
        "projector_tensor_placement": {"status", "backend_name", "device_type", "device_name", "tensor_count", "weight_bytes"},
        "projector_graph_assignment": {"status", "graph_id", "nodes", "operation_count", "assignment_sha256"},
        "projector_graph_execution": {"status", "graph_id", "synchronized", "scheduler_status", "operation_count", "assignment_sha256"},
    }
    for event in events:
        event_type = event.get("event_type")
        if event_type not in event_keys:
            raise ProjectorAttestationError("projector event log contains an unknown or unrelated structured event")
        if set(event) != envelope | event_keys[event_type]:
            raise ProjectorAttestationError("projector event has missing or unexpected fields")
        by_type.setdefault(event_type, []).append(event)
    if len(by_type.get("projector_load", [])) != 1 or len(by_type.get("projector_tensor_placement", [])) != 1:
        raise ProjectorAttestationError("exactly one projector load and tensor-placement event are required")
    load, placement = by_type["projector_load"][0], by_type["projector_tensor_placement"][0]
    if load["sequence"] >= placement["sequence"]:
        raise ProjectorAttestationError("projector load and placement events are out of order")
    if load.get("status") != "loaded" or load.get("projector_type") != "QWEN25VL":
        raise ProjectorAttestationError("projector load event is not a successful Qwen2.5-VL load")
    if load.get("requested_gpu") is not True:
        raise ProjectorAttestationError("projector GPU placement was not requested")
    if load.get("selected_device_type") != "GPU" or load.get("selected_device_name") != expected["cuda_device_name"]:
        raise ProjectorAttestationError("projector loader did not select the configured CUDA device")
    if placement.get("status") != "allocated" or placement.get("device_type") != "GPU":
        raise ProjectorAttestationError("projector tensor buffer placement is not confirmed on a GPU")
    if placement.get("backend_name") != expected["cuda_backend_name"] or placement.get("device_name") != expected["cuda_device_name"]:
        raise ProjectorAttestationError("projector tensor buffer is not on the configured CUDA device")
    if (not isinstance(placement.get("tensor_count"), int) or isinstance(placement.get("tensor_count"), bool)
            or placement["tensor_count"] < 1):
        raise ProjectorAttestationError("projector tensor placement has no allocated tensors")
    if (not isinstance(placement.get("weight_bytes"), int) or isinstance(placement.get("weight_bytes"), bool)
            or placement["weight_bytes"] < 1):
        raise ProjectorAttestationError("projector tensor placement has no allocated weight bytes")

    assignments = by_type.get("projector_graph_assignment", [])
    executions = by_type.get("projector_graph_execution", [])
    if not assignments or len(assignments) != len(executions):
        raise ProjectorAttestationError("each projector graph assignment requires one execution result")
    if max(event["sequence"] for event in [load, placement]) >= min(event["sequence"] for event in assignments + executions):
        raise ProjectorAttestationError("projector graph events occur before the load and placement events")
    assignment_by_id: dict[str, dict[str, Any]] = {}
    for event in assignments:
        graph_id = event.get("graph_id")
        nodes = event.get("nodes")
        if not isinstance(graph_id, str) or not graph_id or graph_id in assignment_by_id:
            raise ProjectorAttestationError("projector graph assignment ID is missing or duplicated")
        if event.get("status") != "assigned" or not isinstance(nodes, list) or not nodes:
            raise ProjectorAttestationError("projector graph assignment is incomplete")
        canonical = json.dumps(nodes, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        if event.get("assignment_sha256") != digest:
            raise ProjectorAttestationError("projector graph assignment digest is missing or inconsistent")
        for node in nodes:
            if not isinstance(node, dict) or node.get("is_view") is not False:
                raise ProjectorAttestationError("projector graph contains a missing or ambiguous operation record")
            if node.get("backend_name") != expected["cuda_backend_name"] or node.get("device_type") != "GPU" or node.get("device_name") != expected["cuda_device_name"]:
                raise ProjectorAttestationError("CPU fallback, mixed placement, or unknown graph backend is present")
            op = node.get("op")
            if not isinstance(node.get("node_index"), int) or not isinstance(op, str) or not op:
                raise ProjectorAttestationError("projector graph operation identity is malformed")
            if op in {"GGML_OP_NONE", "GGML_OP_RESHAPE", "GGML_OP_VIEW", "GGML_OP_PERMUTE", "GGML_OP_TRANSPOSE"}:
                raise ProjectorAttestationError("projector graph assignment includes a non-computational operation")
        if not isinstance(event.get("operation_count"), int) or isinstance(event.get("operation_count"), bool) or event["operation_count"] != len(nodes):
            raise ProjectorAttestationError("projector graph operation count does not match its records")
        indexes = [node["node_index"] for node in nodes if isinstance(node, dict) and isinstance(node.get("node_index"), int)]
        if len(indexes) != len(nodes) or len(set(indexes)) != len(indexes) or any(index < 0 for index in indexes):
            raise ProjectorAttestationError("projector graph node indices are incomplete or duplicated")
        assignment_by_id[graph_id] = {"event": event, "digest": digest, "count": len(nodes)}

    seen_exec: set[str] = set()
    for event in executions:
        graph_id = event.get("graph_id")
        assigned = assignment_by_id.get(graph_id)
        if assigned is None or graph_id in seen_exec:
            raise ProjectorAttestationError("projector execution is missing its unique graph assignment")
        seen_exec.add(graph_id)
        if event["sequence"] <= assigned["event"]["sequence"]:
            raise ProjectorAttestationError("projector graph execution precedes its assignment")
        if event.get("status") != "success" or event.get("synchronized") is not True or event.get("scheduler_status") != "GGML_STATUS_SUCCESS":
            raise ProjectorAttestationError("projector graph did not complete successfully and synchronously")
        if event.get("assignment_sha256") != assigned["digest"] or event.get("operation_count") != assigned["count"]:
            raise ProjectorAttestationError("projector execution does not bind to its assigned operation graph")
    if seen_exec != set(assignment_by_id):
        raise ProjectorAttestationError("one or more projector graph assignments have no completed execution")
    return {
        "status": "source_event_sequence_valid_synthetic_or_unapproved",
        "event_count": len(events),
        "graph_execution_count": len(assignments),
        "projector_tensor_count": placement["tensor_count"],
        "projector_weight_bytes": placement["weight_bytes"],
        "profile_id": expected["profile_id"],
        "process_id": expected["process_id"],
        "launch_id": expected["launch_id"],
        "model_load_id": expected["model_load_id"],
    }


def validate_active_projector_attestation(event_log_path: str | Path, snapshot: Mapping[str, Any], expected: Mapping[str, Any]) -> dict[str, Any]:
    """Public gate: no instrumented binary is approved, so this always blocks today."""
    fingerprint = (str(expected.get("profile_id", "")), str(expected.get("executable_sha256", "")), str(expected.get("mtmd_sha256", "")))
    if fingerprint not in APPROVED_RUNTIME_FINGERPRINTS:
        raise ProjectorAttestationError("no independently reviewed instrumented runtime fingerprint is approved; projector execution remains blocked")
    data = _read_snapshotted_bytes(event_log_path, snapshot)
    return _validate_source_event_sequence(_parse_event_lines(data), expected)

