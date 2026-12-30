"""Narrow local Standard Qwen3B Analyse memory policy.

This policy does not alter server launch floors, research-runner defaults,
Phase 25 application-runtime policy, or other model requirements.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
POLICY_PATH = PROJECT_ROOT / "configs" / "local_standard_analyse_resource_policy.v1.json"
POLICY_ID = "local-standard-qwen3b-analyse-ram3-v1"
DEFAULT_MINIMUM_RAM_GIB = 4.0
DEFAULT_MINIMUM_VRAM_GIB = 2.0
DEFAULT_WINDOWS_RESERVE_GIB = 3.0


def load_policy(path: Path = POLICY_PATH) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    scope = value.get("scope") if isinstance(value, dict) else None
    if (value.get("schema") != "tavci-local-standard-analyse-resource-policy-v1"
            or value.get("policy_id") != POLICY_ID
            or scope != {"analysis_mode": "standard", "registry_key": "gguf-qwen2.5-vl-3b",
                         "model_alias": "tavci-qwen2.5-vl-3b", "loopback_host": "127.0.0.1", "port": 8091}
            or value.get("minimum_available_ram_gib") != 3.0
            or value.get("minimum_free_vram_gib") != 2.0
            or value.get("windows_ram_reserve_gib") != 3.0
            or value.get("maximum_inflight_requests") != 1
            or type(value.get("maximum_resource_telemetry_age_seconds")) not in (int, float)
            or not math.isfinite(float(value["maximum_resource_telemetry_age_seconds"]))
            or value["maximum_resource_telemetry_age_seconds"] <= 0
            or value.get("measure_before_and_after_request") is not True
            or value.get("available_ram_includes_reclaimable_memory") is not True
            or value.get("reserve_is_not_subtracted_twice") is not True):
        raise ValueError("local Standard Qwen3B Analyse resource policy is malformed or outside its approved scope")
    return value


def minimum_ram_for_model(registry_key: str, *, application_analysis_mode: str | None = None) -> float:
    """Return 3 GiB only for Standard Qwen3B; all other modes/models stay at 4 GiB."""
    if registry_key == "gguf-qwen2.5-vl-3b" and application_analysis_mode is None:
        return float(load_policy()["minimum_available_ram_gib"])
    return DEFAULT_MINIMUM_RAM_GIB


def is_standard_qwen3b_server(server: Any) -> bool:
    policy = load_policy()
    model = getattr(server, "model", None)
    projector = getattr(server, "mmproj", None)
    return bool(
        getattr(server, "alias", None) == policy["scope"]["model_alias"]
        and getattr(server, "host", "127.0.0.1") == policy["scope"]["loopback_host"]
        and getattr(server, "port", None) == policy["scope"]["port"]
        and getattr(model, "name", None) == "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
        and getattr(projector, "name", None) == "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    )


def evaluate_request_resources(snapshot: Mapping[str, Any], *, now: dt.datetime | None = None,
                               policy: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Validate one timestamped resource sample without subtracting the reserve twice."""
    policy = dict(policy or load_policy())
    blockers: list[str] = []
    captured = snapshot.get("captured_at_utc") if isinstance(snapshot, Mapping) else None
    try:
        captured_at = dt.datetime.fromisoformat(str(captured).replace("Z", "+00:00"))
        if captured_at.tzinfo is None:
            raise ValueError("timezone missing")
        current = now or dt.datetime.now(dt.timezone.utc)
        age = (current - captured_at.astimezone(dt.timezone.utc)).total_seconds()
        if age < 0 or age > float(policy["maximum_resource_telemetry_age_seconds"]):
            blockers.append("resource telemetry is stale or from the future")
    except (TypeError, ValueError, OverflowError):
        age = None
        blockers.append("timestamped resource telemetry is missing or invalid")
    def number(name: str) -> float | None:
        value = snapshot.get(name) if isinstance(snapshot, Mapping) else None
        if type(value) not in (int, float) or not math.isfinite(float(value)) or float(value) < 0:
            blockers.append(f"{name} telemetry is missing or invalid")
            return None
        return float(value)
    ram = number("host_ram_available_gib")
    vram = number("gpu_vram_free_gib")
    gpu_available = snapshot.get("gpu_available") if isinstance(snapshot, Mapping) else None
    if gpu_available is not True:
        blockers.append("CUDA availability is false or unknown")
    if ram is not None and ram < float(policy["minimum_available_ram_gib"]):
        blockers.append(f"available host RAM {ram:.2f} GiB is below the {policy['minimum_available_ram_gib']:.2f} GiB local request floor")
    if vram is not None and vram < float(policy["minimum_free_vram_gib"]):
        blockers.append(f"free VRAM {vram:.2f} GiB is below the {policy['minimum_free_vram_gib']:.2f} GiB minimum")
    # Available RAM already represents free/reclaimable application memory. The
    # Windows reserve remains policy metadata and is deliberately not subtracted.
    return {"ready": not blockers, "blockers": blockers, "age_seconds": age,
            "host_ram_available_gib": ram, "gpu_vram_free_gib": vram,
            "minimum_available_ram_gib": float(policy["minimum_available_ram_gib"]),
            "minimum_free_vram_gib": float(policy["minimum_free_vram_gib"]),
            "windows_ram_reserve_gib": float(policy["windows_ram_reserve_gib"]),
            "reserve_subtracted_from_available_ram": False}
