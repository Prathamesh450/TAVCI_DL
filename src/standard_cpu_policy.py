"""Versioned, local-only resource policy for Standard Visual Understanding.

This policy deliberately has no CUDA/VRAM admission path. Research modes use
their separate CUDA-required validators and are not affected by this module.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs" / "tavci_standard_cpu_runtime_policy.v2.json"
POLICY_ID = "tavci-standard-cpu-sequential-v2"
STANDARD_CPU_REQUEST_LOCK = threading.Lock()
CPU_GGUF_PROFILE_PATH = PROJECT_ROOT / "configs" / "tavci_standard_cpu_qwen3b_gguf.v2.json"


def load_cpu_gguf_profile(path: Path = CPU_GGUF_PROFILE_PATH) -> dict[str, Any]:
    """Load the narrowly scoped Qwen GGUF CPU profile; reject GPU/research drift."""
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    server = value.get("server", {}) if isinstance(value, dict) else {}
    scope = {"analysis_mode": "standard", "execution_device": "cpu", "research_output": False,
             "remote_inference": False, "cuda_required": False}
    if (not isinstance(value, dict)
            or value.get("schema") != "tavci-standard-cpu-qwen3b-gguf-profile-v2"
            or value.get("profile_id") != "tavci-standard-cpu-qwen2.5-vl-3b-q4km-sequential-v2"
            or value.get("scope") != scope
            or value.get("registry_key") != "gguf-qwen2.5-vl-3b-cpu"
            or server.get("host") != "127.0.0.1" or server.get("port") != 8094
            or server.get("alias") != "tavci-qwen2.5-vl-3b-cpu"
            or server.get("context_size") != 2048 or server.get("threads") != 8
            or server.get("batch_size") != 512 or server.get("ubatch_size") != 128
            or server.get("gpu_layers") != 0 or server.get("device") != "none"
            or server.get("mmproj_device") != "none" or server.get("mmproj_offload") is not False
            or server.get("kv_offload") is not False or server.get("parallel") != 1
            or server.get("local_only") is not True or server.get("automatic_downloads") is not False
            or value.get("resource_policy", {}).get("windows_ram_reserve_gib_informational") != 3.0
            or value.get("resource_policy", {}).get("reserve_is_admission_gate") is not False
            or value.get("resource_policy", {}).get("critical_commit_pressure_percent") != 95.0
            or value.get("assets", {}).get("model_path") != "models/gguf/Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
            or value.get("assets", {}).get("model_sha256") != "d02fe9b69ad8cadbbd228e387667af66612c44bed29ffc8eb1e7caf9ac486c12"
            or value.get("assets", {}).get("projector_path") != "models/gguf/mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
            or value.get("assets", {}).get("projector_sha256") != "980c9b2f78c04e6cff93d277ada09e768394f112d75db3b4e9dea8a69f9fb904"
            or value.get("executable", {}).get("sha256") != "1c7872a83a1dc2db2334734b15a38540e3a0279e16093d4fb0ef37d40939e387"
            or value.get("api", {}).get("require_process_owned_listener") is not True
            or value.get("api", {}).get("require_successful_multimodal_smoke_for_analyse") is not False):
        raise ValueError("Standard CPU Qwen GGUF profile is invalid or outside its CPU-only scope")
    return value


def resolve_cpu_gguf_server_executable(profile: Mapping[str, Any] | None = None) -> Path:
    profile = profile or load_cpu_gguf_profile()
    record = profile["executable"]
    configured = os.environ.get(record["environment_override"], "").strip()
    return Path(configured or record["path"]).expanduser().resolve(strict=False)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_cpu_gguf_executable(executable: Path, profile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Check the selected local executable fingerprint and its CPU CLI capabilities."""
    profile = profile or load_cpu_gguf_profile()
    path = Path(executable).resolve(strict=False)
    if not path.is_file():
        return {"ready": False, "reason": "configured llama-server executable does not exist", "path": str(path)}
    try:
        actual = file_sha256(path)
        expected = str(profile["executable"]["sha256"]).lower()
        if actual != expected:
            return {"ready": False, "reason": "llama-server SHA-256 differs from the CPU profile's verified build", "path": str(path),
                    "expected_sha256": expected, "actual_sha256": actual}
        help_result = subprocess.run([str(path), "--help"], cwd=str(path.parent), capture_output=True,
                                      text=True, timeout=15, check=False)
        help_text = (help_result.stdout or "") + "\n" + (help_result.stderr or "")
        required = ("--model", "--mmproj", "--ctx-size", "--n-gpu-layers", "--device",
                    "--mmproj-device", "--no-mmproj-offload", "--no-kv-offload", "--parallel",
                    "--alias", "--host", "--port")
        missing = [flag for flag in required if flag not in help_text]
        if help_result.returncode != 0 or missing:
            return {"ready": False, "reason": "installed llama-server does not prove all required CPU/multimodal flags",
                    "path": str(path), "sha256": actual, "version_exit_code": help_result.returncode,
                    "missing_flags": missing}
        return {"ready": True, "path": str(path), "sha256": actual,
                "build": profile["executable"]["build"], "source_commit": profile["executable"]["source_commit"],
                "help_exit_code": help_result.returncode, "verified_flags": list(required)}
    except (OSError, subprocess.SubprocessError) as exc:
        return {"ready": False, "reason": f"llama-server CPU capability inspection failed: {type(exc).__name__}",
                "path": str(path)}


def verify_cpu_gguf_assets(model_path: Path, projector_path: Path,
                           profile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    profile = profile or load_cpu_gguf_profile()
    try:
        from .llama_cpp_backend import _manifest_file_record
    except ImportError:
        from src.llama_cpp_backend import _manifest_file_record
    results = []
    for label, path, expected_key in (
            ("model", Path(model_path), "model_sha256"),
            ("projector", Path(projector_path), "projector_sha256")):
        if not path.is_file():
            return {"ready": False, "reason": f"configured GGUF {label} is missing", "path": str(path)}
        try:
            with path.open("rb") as stream:
                if stream.read(4) != b"GGUF":
                    return {"ready": False, "reason": f"configured GGUF {label} has an invalid header", "path": str(path)}
            actual = file_sha256(path)
        except OSError as exc:
            return {"ready": False, "reason": f"configured GGUF {label} could not be read: {type(exc).__name__}", "path": str(path)}
        expected = str(profile["assets"][expected_key]).lower()
        if actual != expected:
            return {"ready": False, "reason": f"configured GGUF {label} SHA-256 differs from the versioned CPU profile",
                    "path": str(path), "expected_sha256": expected, "actual_sha256": actual}
        manifest = _manifest_file_record(path)
        recorded = str(manifest.get("recorded_sha256") or "").lower()
        if (manifest.get("integrity_verified") is not True
                or manifest.get("trusted_digest_matched") is not True
                or recorded != actual):
            return {"ready": False, "reason": f"configured GGUF {label} does not match the trusted local GGUF manifest",
                    "path": str(path), "actual_sha256": actual,
                    "manifest_sha256": recorded or None, "manifest": manifest.get("manifest")}
        results.append({"kind": label, "path": str(path.resolve()), "sha256": actual, "size_bytes": path.stat().st_size})
    return {"ready": True, "files": results}


def estimate_cpu_gguf_working_set(model_path: Path, projector_path: Path,
                                  profile: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Estimate file-backed weights plus explicit runtime/context workspace allowances."""
    profile = profile or load_cpu_gguf_profile()
    model_bytes = Path(model_path).stat().st_size
    projector_bytes = Path(projector_path).stat().st_size
    weights_gib = (model_bytes + projector_bytes) / float(1024 ** 3)
    policy = profile["resource_policy"]
    runtime_overhead = float(policy["model_runtime_overhead_gib"])
    context_image = float(policy["context_and_image_workspace_gib"])
    operation = weights_gib + runtime_overhead + context_image
    provisional_required = operation + float(policy["request_headroom_gib"])
    return {"model_bytes": model_bytes, "projector_bytes": projector_bytes,
            "weights_gib": round(weights_gib, 3), "runtime_overhead_gib": runtime_overhead,
            "context_and_image_workspace_gib": context_image,
            "estimated_cpu_working_set_gib": round(operation, 3),
            "minimum_start_available_ram_gib": None,
            "provisional_estimate_equivalent_ram_gib_informational": round(provisional_required, 3),
            "estimate_status": policy["memory_estimate_status"],
            "assumption": "Both GGUF files are mapped/read by the CPU server; stated runtime and 2048-context/image workspace allowances are provisional and must be replaced by measured startup and request peaks."}


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected_scope = {"analysis_mode": "standard", "execution_device": "cpu",
                      "remote_inference": False, "cuda_required": False,
                      "research_output": False}
    if (not isinstance(value, dict)
            or value.get("schema") != "tavci-standard-cpu-runtime-policy-v2"
            or value.get("policy_id") != POLICY_ID
            or value.get("scope") != expected_scope
            or value.get("memory_admission") != "critical_os_pressure_only"
            or value.get("windows_ram_reserve_gib_informational") != 3.0
            or value.get("reserve_is_admission_gate") is not False
            or value.get("critical_commit_pressure_percent") != 95.0
            or value.get("critical_physical_memory_pressure_percent") != 95.0
            or value.get("maximum_inflight_requests") != 1
            or value.get("require_gpu_vram_measurement") is not False
            or value.get("require_cuda_attestation") is not False
            or value.get("require_local_files_only") is not True
            or value.get("automatic_retry") is not False
            or value.get("cross_model_execution") != "sequential_generator_release_then_verifier"):
        raise ValueError("Standard CPU resource policy is malformed or exceeds its versioned scope")
    return value


def _resource_pressure(snapshot: Mapping[str, Any], *, now: dt.datetime | None,
                       policy: Mapping[str, Any]) -> tuple[list[str], dict[str, Any]]:
    """Report measured memory; block only on fresh, reliable critical pressure."""
    blockers: list[str] = []
    ram = snapshot.get("host_ram_available_gib") if isinstance(snapshot, Mapping) else None
    ram_value = float(ram) if type(ram) in (int, float) and math.isfinite(float(ram)) and float(ram) >= 0 else None
    total_commit = snapshot.get("system_commit_limit_gib") if isinstance(snapshot, Mapping) else None
    available_commit = snapshot.get("system_commit_available_gib") if isinstance(snapshot, Mapping) else None
    used_percent = snapshot.get("system_commit_used_percent") if isinstance(snapshot, Mapping) else None
    valid_commit = (all(type(v) in (int, float) and math.isfinite(float(v)) for v in
                        (total_commit, available_commit, used_percent))
                    and float(total_commit) > 0 and 0 <= float(available_commit) <= float(total_commit)
                    and 0 <= float(used_percent) <= 100)
    if not valid_commit:
        commit_diagnostic = "unavailable_or_invalid"
    else:
        commit_diagnostic = "measured"
    memory_load = snapshot.get("windows_memory_load_percent") if isinstance(snapshot, Mapping) else None
    valid_memory_load = (type(memory_load) in (int, float) and math.isfinite(float(memory_load))
                         and 0 <= float(memory_load) <= 100)
    captured = snapshot.get("captured_at_utc") if isinstance(snapshot, Mapping) else None
    age = None
    try:
        captured_at = dt.datetime.fromisoformat(str(captured).replace("Z", "+00:00"))
        if captured_at.tzinfo is None:
            raise ValueError("timezone missing")
        current = now or dt.datetime.now(dt.timezone.utc)
        age = (current - captured_at.astimezone(dt.timezone.utc)).total_seconds()
        telemetry_fresh = 0 <= age <= float(policy["maximum_resource_telemetry_age_seconds"])
    except (TypeError, ValueError, OverflowError):
        telemetry_fresh = False
    # An old or malformed sample is not reliable evidence of a current critical
    # condition. Keep it visible as a diagnostic, but do not invent a RAM floor.
    if telemetry_fresh and valid_commit and float(used_percent) >= float(policy["critical_commit_pressure_percent"]):
        blockers.append(f"Windows system commit pressure is critical ({float(used_percent):.1f}% used)")
    if (telemetry_fresh and valid_memory_load
            and float(memory_load) >= float(policy["critical_physical_memory_pressure_percent"])):
        blockers.append(f"Windows physical memory pressure is critical ({float(memory_load):.1f}% used)")
    return blockers, {"host_ram_available_gib": ram_value,
        "system_commit_limit_gib": float(total_commit) if valid_commit else None,
        "system_commit_available_gib": float(available_commit) if valid_commit else None,
        "system_commit_used_percent": float(used_percent) if valid_commit else None,
        "windows_memory_load_percent": float(memory_load) if valid_memory_load else None,
        "age_seconds": age, "telemetry_fresh": telemetry_fresh,
        "system_commit_telemetry_status": commit_diagnostic,
        "memory_telemetry_status": "measured" if valid_memory_load else "unavailable_or_invalid"}


def evaluate_standard_cpu_resources(snapshot: Mapping[str, Any], *,
                                    expected_operation_ram_gib: float | None = None,
                                    now: dt.datetime | None = None,
                                    policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Standard CPU gate: reject fresh critical OS pressure, not RAM estimates."""
    policy = dict(policy or load_policy())
    blockers, metrics = _resource_pressure(snapshot, now=now, policy=policy)
    estimate = (float(expected_operation_ram_gib) if type(expected_operation_ram_gib) in (int, float)
                and math.isfinite(float(expected_operation_ram_gib)) and float(expected_operation_ram_gib) >= 0
                else None)
    return {"ready": not blockers, "blockers": blockers, **metrics,
            "minimum_available_ram_gib": None,
            "windows_ram_reserve_gib_informational": float(policy["windows_ram_reserve_gib_informational"]),
            "reserve_subtracted_from_available_ram": False,
            "estimated_operation_ram_gib_informational": float(estimate) if estimate is not None else None,
            "admission_stage": "prelaunch",
            "gpu_vram_required": False, "cuda_required": False,
            "policy_id": policy["policy_id"]}


def evaluate_standard_cpu_model_resources(snapshot: Mapping[str, Any], *,
                                          expected_operation_ram_gib: float,
                                          now: dt.datetime | None = None,
                                          policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """CPU model admission; estimates are diagnostics and never RAM thresholds."""
    result = evaluate_standard_cpu_resources(snapshot, now=now, policy=policy)
    estimate = expected_operation_ram_gib
    valid_estimate = (type(estimate) in (int, float) and math.isfinite(float(estimate))
                      and float(estimate) >= 0)
    result["estimated_model_operation_ram_gib_informational"] = float(estimate) if valid_estimate else None
    result["required_available_ram_gib"] = None
    return result


def evaluate_standard_cpu_request_resources(snapshot: Mapping[str, Any], *,
                                            server_process_rss_gib: float | None,
                                            now: dt.datetime | None = None,
                                            policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Post-load gate: measured critical pressure; RSS is diagnostic only."""
    policy = dict(policy or load_policy())
    blockers, metrics = _resource_pressure(snapshot, now=now, policy=policy)
    rss = server_process_rss_gib
    if type(rss) not in (int, float) or not math.isfinite(float(rss)) or float(rss) < 0:
        rss_value = None
    else:
        rss_value = float(rss)
    return {"ready": not blockers, "blockers": blockers, **metrics,
            "server_process_rss_gib": rss_value,
            "minimum_available_ram_gib": None,
            "windows_ram_reserve_gib_informational": float(policy["windows_ram_reserve_gib_informational"]),
            "reserve_subtracted_from_available_ram": False,
            "admission_stage": "post_load_request",
            "gpu_vram_required": False, "cuda_required": False,
            "policy_id": policy["policy_id"]}
