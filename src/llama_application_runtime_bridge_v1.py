"""Fail-closed application gate for the separately versioned Qwen runtime contract.

This is not the legacy schema-3 parser and it never treats a requested GPU flag
or a historical diagnostic receipt as live evidence. The application must
provide a fresh, process-bound bridge-v1 runtime record; research use additionally
requires an explicit fingerprint entry in the checked-in approval registry.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import datetime
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IDENTITY_CONFIG = PROJECT_ROOT / "configs" / "tavci_qwen_candidate_identity.v1.json"
APPROVAL_REGISTRY = PROJECT_ROOT / "configs" / "tavci_qwen_runtime_approvals.v1.json"
APP_RUNTIME_RECORD = PROJECT_ROOT / "results" / "llama_logs" / "tavci-qwen3b-app-runtime-v1.json"
APP_RUNTIME_SCHEMA = "tavci-qwen-application-runtime-v1"
DIAGNOSTIC_VALIDATOR = PROJECT_ROOT / "research" / "phase_reports" / "llama_cuda_diagnostics" / "phase24_7_10" / "diagnostic_runtime_validator_v4.py"
MIN_PRELAUNCH_RAM_GIB = 4.0
MIN_RUNTIME_RAM_GIB = 4.0
MIN_FREE_VRAM_GIB = 2.0
WINDOWS_RAM_RESERVE_GIB = 3.0
PREVIEW_IMAGE_SHA256 = "e248857f28cf3755780bc058258016c3f4d749a3fb61a84aa2582c59078e426b"
APP_PORT = 8093
PREVIEW_IMAGE_PATH = PROJECT_ROOT / "assets" / "tavci_geometric_shapes_v1.png"


def load_preview_image_bytes(path: Path | None = None) -> bytes:
    """Read the single deterministic engineering image and verify its exact bytes."""
    resolved = Path(path or os.environ.get("EAIC_TAVCI_PREVIEW_IMAGE", PREVIEW_IMAGE_PATH))
    payload = resolved.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PREVIEW_IMAGE_SHA256:
        raise ValueError("Engineering Preview image does not match the pinned geometric test image.")
    return payload


def is_approved_preview_image(payload: bytes) -> bool:
    return hashlib.sha256(payload).hexdigest() == PREVIEW_IMAGE_SHA256


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def load_identity_config(path: Path = IDENTITY_CONFIG) -> dict[str, Any]:
    value = _read_json(Path(path))
    if value.get("schema") != "tavci-qwen-candidate-identity-v1":
        raise ValueError("unsupported candidate identity configuration")
    endpoint = value.get("endpoint_host"), value.get("endpoint_port")
    if endpoint[0] != "127.0.0.1" or type(endpoint[1]) is not int or not (1024 <= endpoint[1] <= 65535):
        raise ValueError("application endpoint must be a configured IPv4 loopback port")
    if endpoint[1] in {8091, 8092}:
        raise ValueError("application endpoint may not use protected legacy port 8091 or diagnostic port 8092")
    if (value.get("alias") != "tavci-qwen2.5-vl-3b" or value.get("context_size") != 2048
            or value.get("requested_gpu_layers") != 99 or value.get("parallel") != 1):
        raise ValueError("candidate launch profile differs from the reviewed Qwen3B settings")
    identity = value.get("identity")
    if not isinstance(identity, Mapping) or not isinstance(identity.get("dlls"), list):
        raise ValueError("pinned executable/model/projector/DLL identity is missing")
    if (identity.get("build_id") != value.get("build_id")
            or not all(_sha256(identity.get(field)) for field in
                       ("executable_sha256", "model_sha256", "projector_sha256"))):
        raise ValueError("pinned candidate identity is malformed")
    dll_names = []
    for row in identity["dlls"]:
        if (not isinstance(row, Mapping) or not isinstance(row.get("name"), str) or not row["name"].strip()
                or not _sha256(row.get("sha256")) or type(row.get("must_be_loaded")) is not bool):
            raise ValueError("pinned DLL identity inventory is malformed")
        dll_names.append(row["name"].casefold())
    if not dll_names or len(set(dll_names)) != len(dll_names):
        raise ValueError("pinned DLL identity inventory is empty or duplicated")
    policy = value.get("memory_policy")
    if (not isinstance(policy, Mapping) or policy.get("prelaunch_available_ram_gib") != MIN_PRELAUNCH_RAM_GIB
            or policy.get("runtime_available_ram_gib") != MIN_RUNTIME_RAM_GIB
            or policy.get("windows_ram_reserve_gib") != WINDOWS_RAM_RESERVE_GIB
            or policy.get("minimum_free_vram_gib") != MIN_FREE_VRAM_GIB
            or policy.get("reserve_is_not_subtracted_twice") is not True):
        raise ValueError("candidate memory policy differs from the protected 4/4/3/2 GiB floors")
    return value


def configured_application_port(path: Path = IDENTITY_CONFIG) -> int:
    return int(load_identity_config(path)["endpoint_port"])


def load_approval_registry(path: Path = APPROVAL_REGISTRY) -> dict[str, Any]:
    value = _read_json(Path(path))
    if value.get("schema") != "tavci-qwen-research-approvals-v1" or not isinstance(value.get("approvals"), list):
        raise ValueError("invalid research-runtime approval registry")
    for item in value["approvals"]:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k].strip()
                                                  for k in ("fingerprint_sha256", "approval_id", "reviewer", "approved_at_utc")):
            raise ValueError("approval entries must identify a reviewer, approval ID, timestamp, and fingerprint")
    return value


def runtime_fingerprint(identity: Mapping[str, Any]) -> str:
    """Hash only immutable runtime identities, with canonical JSON ordering."""
    components = identity.get("dlls")
    if not isinstance(components, list):
        raise ValueError("runtime DLL identities are missing")
    normalized = []
    for row in components:
        if not isinstance(row, Mapping):
            raise ValueError("malformed DLL identity")
        name, digest = row.get("name"), row.get("sha256")
        if not isinstance(name, str) or not name or not _sha256(digest):
            raise ValueError("malformed DLL name or SHA-256")
        normalized.append({"name": name.casefold(), "sha256": digest.lower()})
    normalized.sort(key=lambda row: row["name"])
    identity_projection = {
        "build_id": identity.get("build_id"),
        "executable_sha256": identity.get("executable_sha256"),
        "model_sha256": identity.get("model_sha256"),
        "projector_sha256": identity.get("projector_sha256"),
        "dlls": normalized,
    }
    if not all(_sha256(identity_projection[k]) for k in ("executable_sha256", "model_sha256", "projector_sha256")):
        raise ValueError("runtime fingerprint is missing an executable/model/projector SHA-256")
    if not isinstance(identity_projection["build_id"], str) or not identity_projection["build_id"]:
        raise ValueError("runtime fingerprint is missing a build identity")
    payload = json.dumps(identity_projection, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value.lower())


def _positive_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and float(value) > 0


def _validate_source_diagnostic(source: Mapping[str, Any]) -> dict[str, Any]:
    """Independently validate explicitly referenced diagnostic-v4 evidence and receipt.

    No directory scan or default historical receipt is used. A source is considered
    accepted only when the phase's pinned validator accepts both the immutable
    evidence record and its write-once live receipt.
    """
    try:
        evidence_path = Path(str(source.get("evidence_path", "")))
        receipt_path = Path(str(source.get("receipt_path", "")))
        launch_id = source.get("launch_id")
        if (not evidence_path.is_absolute() or not receipt_path.is_absolute()
                or not isinstance(launch_id, str) or not launch_id.strip()):
            return {"accepted": False, "reason": "source diagnostic paths or launch identity are invalid"}
        evidence_raw = evidence_path.read_bytes()
        receipt_raw = receipt_path.read_bytes()
        if (hashlib.sha256(evidence_raw).hexdigest() != source.get("evidence_sha256")
                or hashlib.sha256(receipt_raw).hexdigest() != source.get("receipt_sha256")):
            return {"accepted": False, "reason": "source evidence or live receipt SHA-256 mismatch"}
        evidence = json.loads(evidence_raw.decode("utf-8"))
        receipt = json.loads(receipt_raw.decode("utf-8"))
        if evidence.get("synthetic") is not False:
            return {"accepted": False, "reason": "synthetic source diagnostic evidence is not accepted"}
        spec = importlib.util.spec_from_file_location("tavci_phase24_7_10_runtime_validator", DIAGNOSTIC_VALIDATOR)
        if spec is None or spec.loader is None:
            return {"accepted": False, "reason": "pinned diagnostic-v4 validator is unavailable"}
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        receipt_check = validator.validate_live_validation_receipt(
            receipt_path, expected_launch_id=launch_id,
            expected_evidence_sha256=source.get("evidence_sha256"))
        if receipt_check.get("status") != "LIVE_RECEIPT_VALID":
            return {"accepted": False, "reason": "source live receipt failed its pinned validator"}
        classification = receipt_check.get("validator_classification")
        if classification != "DIAGNOSTIC_RUNTIME_EVIDENCE_ACCEPTED":
            return {"accepted": False, "reason": "source diagnostic receipt is not accepted by its pinned validator"}
        validated_at = receipt.get("validated_at_utc")
        check_time = datetime.datetime.fromisoformat(str(validated_at).replace("Z", "+00:00"))
        evidence_check = validator.validate_evidence(evidence, project_root=PROJECT_ROOT, now=check_time)
        if evidence_check.get("classification") != "DIAGNOSTIC_RUNTIME_EVIDENCE_ACCEPTED":
            return {"accepted": False, "reason": "source diagnostic evidence failed full v4 revalidation"}
        if evidence_check.get("production_approval") != "not_granted" or evidence_check.get("analyse_enabled") is not False:
            return {"accepted": False, "reason": "diagnostic source improperly claims production approval"}
        return {"accepted": True, "classification": classification,
                "evidence_sha256": source["evidence_sha256"], "receipt_sha256": source["receipt_sha256"],
                "launch_id": launch_id}
    except Exception as exc:  # all malformed, absent or incompatible evidence fails closed
        return {"accepted": False, "reason": f"source diagnostic validation failed: {type(exc).__name__}"}


def validate_runtime_record(record: Mapping[str, Any], *, live: Mapping[str, Any],
                            resources: Mapping[str, Any], verification_ready: bool,
                            mode: str, identity_config: Mapping[str, Any] | None = None,
                            approval_registry: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check current app process, live v4 evidence, resources, and optional approval."""
    blockers: list[str] = []
    if identity_config is None:
        identity_config = load_identity_config()
    if approval_registry is None:
        approval_registry = load_approval_registry()
    if mode not in {"engineering_preview", "official_research"}:
        blockers.append("unsupported analysis mode")
    if not isinstance(record, Mapping) or record.get("schema") != APP_RUNTIME_SCHEMA:
        blockers.append("current application runtime bridge v1 evidence is missing or has an unsupported schema")
        return {"ready": False, "blockers": blockers, "fingerprint_sha256": None, "approval": None}
    if record.get("synthetic") is not False:
        blockers.append("synthetic runtime evidence cannot establish readiness")
    if record.get("capture_status") != "accepted":
        blockers.append("runtime evidence has not passed the complete live validator")
    if record.get("source_receipt_classification") != "DIAGNOSTIC_RUNTIME_EVIDENCE_ACCEPTED" or record.get("source_receipt_accepted") is not True:
        blockers.append("an accepted live CUDA/projector diagnostic receipt is required")
    source_validation = record.get("_bridge_source_validation")
    if not isinstance(source_validation, Mapping) or source_validation.get("accepted") is not True:
        blockers.append("the explicitly referenced diagnostic-v4 evidence/receipt did not pass independent revalidation")
    elif (source_validation.get("classification") != record.get("source_receipt_classification")
          or source_validation.get("receipt_sha256") != record.get("source_receipt_sha256")):
        blockers.append("app runtime source receipt identity differs from the independently revalidated receipt")
    if not _sha256(record.get("source_receipt_sha256")):
        blockers.append("accepted source receipt hash is missing")

    expected = identity_config.get("identity", {})
    identity = record.get("identity") if isinstance(record.get("identity"), Mapping) else {}
    recorded_endpoint = record.get("endpoint") if isinstance(record.get("endpoint"), Mapping) else {}
    configured_port = identity_config.get("endpoint_port") if isinstance(identity_config, Mapping) else None
    if (recorded_endpoint.get("host") != "127.0.0.1" or recorded_endpoint.get("port") != configured_port
            or recorded_endpoint.get("health_ok") is not True
            or recorded_endpoint.get("served_alias") != identity_config.get("alias")):
        blockers.append("runtime record endpoint does not match the configured healthy loopback model endpoint")
    if identity.get("build_id") != expected.get("build_id"):
        blockers.append("llama.cpp build identity does not match the pinned candidate")
    for field in ("executable_sha256", "model_sha256", "projector_sha256"):
        if identity.get(field) != expected.get(field):
            blockers.append(f"{field.replace('_', ' ')} does not match the pinned candidate")
    expected_dlls = expected.get("dlls", [])
    actual_dlls = identity.get("dlls", [])
    if not isinstance(expected_dlls, list) or not isinstance(actual_dlls, list):
        blockers.append("DLL identity inventory is malformed")
    else:
        expected_names = [r.get("name", "").casefold() for r in expected_dlls if isinstance(r, Mapping)]
        actual_names = [r.get("name", "").casefold() for r in actual_dlls if isinstance(r, Mapping)]
        if len(set(actual_names)) != len(actual_names) or set(actual_names) != set(expected_names):
            blockers.append("live DLL identity inventory is not an exact match for the pinned runtime")
        actual_by_name = {r.get("name", "").casefold(): r for r in actual_dlls if isinstance(r, Mapping)}
        for expected_row in expected_dlls:
            name = expected_row.get("name", "")
            actual = actual_by_name.get(name.casefold())
            if not actual or actual.get("sha256") != expected_row.get("sha256"):
                blockers.append(f"DLL identity mismatch or missing component: {name}")
            elif expected_row.get("must_be_loaded") is True and actual.get("loaded") is not True:
                blockers.append(f"required CUDA/runtime DLL is not mapped in the live process: {name}")

    try:
        fingerprint = runtime_fingerprint(identity)
    except (TypeError, ValueError):
        fingerprint = None
        blockers.append("runtime fingerprint cannot be calculated")

    live_process = live.get("process") if isinstance(live.get("process"), Mapping) else {}
    live_listener = live.get("listener") if isinstance(live.get("listener"), Mapping) else {}
    if live.get("endpoint_health") is not True or live.get("served_alias") != identity_config.get("alias"):
        blockers.append("configured loopback endpoint is unhealthy or serves the wrong model alias")
    if (live.get("host") != "127.0.0.1" or type(configured_port) is not int
            or live.get("port") != configured_port or configured_port in {8091, 8092}):
        blockers.append("application runtime must use its dedicated configured loopback endpoint (not ports 8091 or 8092)")
    if live_process.get("running") is not True or live_process.get("owned_by_application") is not True:
        blockers.append("the current llama.cpp process is not live and owned by this application session")
    if (live_process.get("pid") != live_listener.get("pid")
            or live_process.get("process_create_time_epoch") != live_listener.get("process_create_time_epoch")
            or live_process.get("executable_path") != live_listener.get("executable_path")
            or live_process.get("executable_path") != live.get("expected_executable_path")
            or live_process.get("executable_sha256") != expected.get("executable_sha256")):
        blockers.append("live process and listener identities do not match the pinned application child")
    if identity.get("pid") != live_process.get("pid") or identity.get("process_create_time_epoch") != live_process.get("process_create_time_epoch"):
        blockers.append("runtime evidence is not bound to the currently running process instance")

    cuda = record.get("cuda") if isinstance(record.get("cuda"), Mapping) else {}
    if cuda.get("initialized") is not True or type(cuda.get("device_count")) is not int or cuda.get("device_count", 0) < 1:
        blockers.append("authentic CUDA initialization evidence is missing")
    placement = record.get("model_layer_placement") if isinstance(record.get("model_layer_placement"), Mapping) else {}
    actual_layers, total_layers = placement.get("actual_gpu_layers"), placement.get("total_model_layers")
    if (type(actual_layers) is not int or type(total_layers) is not int or total_layers <= 0
            or actual_layers != total_layers):
        blockers.append("full actual model-layer GPU placement is not confirmed")
    elif placement.get("requested_gpu_layers") != 99:
        blockers.append("requested GPU-layer configuration differs from the reviewed profile")
    projector = record.get("projector") if isinstance(record.get("projector"), Mapping) else {}
    if (projector.get("loaded") is not True or projector.get("device") != "CUDA0"
            or projector.get("graph_assignment") != "assigned" or projector.get("graph_execution") != "success"
            or projector.get("synchronized") is not True or type(projector.get("operation_count")) is not int
            or projector.get("operation_count", 0) <= 0
            or projector.get("assignment_digest") != projector.get("execution_digest")):
        blockers.append("synchronized CUDA projector execution is missing or inconsistent")

    ram = resources.get("host_ram_available_gib")
    vram = resources.get("gpu_vram_free_gib")
    reserve = resources.get("windows_ram_reserve_gib")
    if not _positive_number(ram) or float(ram) < MIN_RUNTIME_RAM_GIB:
        blockers.append("available host RAM is unknown or below the production 4 GiB floor")
    if not _positive_number(vram) or float(vram) < MIN_FREE_VRAM_GIB:
        blockers.append("free VRAM is unknown or below the 2 GiB floor")
    if reserve != WINDOWS_RAM_RESERVE_GIB:
        blockers.append("the independent 3 GiB Windows reserve policy is not preserved")
    evidence_resources = record.get("resources") if isinstance(record.get("resources"), Mapping) else {}
    if (not _positive_number(evidence_resources.get("host_ram_available_gib"))
            or float(evidence_resources.get("host_ram_available_gib", 0)) < MIN_RUNTIME_RAM_GIB):
        blockers.append("recorded runtime RAM measurement is missing or below the production 4 GiB floor")
    if (not _positive_number(evidence_resources.get("gpu_vram_free_gib"))
            or float(evidence_resources.get("gpu_vram_free_gib", 0)) < MIN_FREE_VRAM_GIB):
        blockers.append("recorded runtime VRAM measurement is missing or below the 2 GiB floor")
    if evidence_resources.get("windows_ram_reserve_gib") != WINDOWS_RAM_RESERVE_GIB:
        blockers.append("recorded runtime evidence does not preserve the independent 3 GiB Windows reserve")
    if verification_ready is not True:
        blockers.append("selected self/cross-model verification strategy is not ready")

    matched_approval = None
    if mode == "official_research":
        approvals = approval_registry.get("approvals", []) if isinstance(approval_registry, Mapping) else []
        matched_approval = next((a for a in approvals if isinstance(a, Mapping)
                                 and a.get("fingerprint_sha256") == fingerprint), None) if fingerprint else None
        if matched_approval is None:
            blockers.append("exact runtime fingerprint has no explicit research approval")
    return {"ready": not blockers, "blockers": blockers, "fingerprint_sha256": fingerprint,
            "approval": dict(matched_approval) if matched_approval else None,
            "mode": mode, "schema": APP_RUNTIME_SCHEMA}


def load_current_app_runtime(path: Path = APP_RUNTIME_RECORD) -> dict[str, Any] | None:
    """Read only the current application attestation slot; never scan old receipts."""
    path = Path(path)
    if not path.is_file():
        return None
    try:
        record = _read_json(path)
        source = record.get("source_diagnostic")
        record["_bridge_source_validation"] = (_validate_source_diagnostic(source)
                                                if isinstance(source, Mapping) else {"accepted": False})
        return record
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None
