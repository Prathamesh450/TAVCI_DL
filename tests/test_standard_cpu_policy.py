import datetime as dt

import pytest

from src.standard_cpu_policy import (
    POLICY_ID, evaluate_standard_cpu_resources, evaluate_standard_cpu_model_resources,
    evaluate_standard_cpu_request_resources, load_policy,
    load_cpu_gguf_profile, estimate_cpu_gguf_working_set,
)


def measured(ram=6.0, *, commit_used=60.0, memory_load=60.0, rss=2.0):
    return {"host_ram_available_gib":ram, "system_commit_limit_gib":16.0,
        "system_commit_available_gib":16.0 * (1.0 - commit_used / 100.0),
        "system_commit_used_percent":commit_used, "windows_memory_load_percent":memory_load,
        "server_process_rss_gib":rss,
        "captured_at_utc":dt.datetime.now(dt.timezone.utc).isoformat()}


@pytest.mark.parametrize("ram", [0.25, 1.94, 2.99, 3.0, 5.581])
def test_standard_cpu_has_no_fixed_ram_floor_and_does_not_probe_cuda(ram):
    result = evaluate_standard_cpu_resources(measured(ram))
    assert result["ready"] is True
    assert result["policy_id"] == POLICY_ID
    assert result["minimum_available_ram_gib"] is None
    assert result["windows_ram_reserve_gib_informational"] == 3.0
    assert result["gpu_vram_required"] is False
    assert result["cuda_required"] is False
    assert result["reserve_subtracted_from_available_ram"] is False


def test_cpu_model_estimates_and_missing_ram_are_informational_only():
    check = evaluate_standard_cpu_model_resources(
        measured(None), expected_operation_ram_gib=200.0)
    assert check["ready"]
    assert check["blockers"] == []
    assert check["estimated_model_operation_ram_gib_informational"] == 200.0
    assert load_policy()["windows_ram_reserve_gib_informational"] == 3.0
    assert load_policy()["reserve_is_admission_gate"] is False


def test_stale_or_missing_pressure_telemetry_is_reported_not_used_as_ram_floor():
    assert evaluate_standard_cpu_resources(measured(None))["ready"]
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=2)).isoformat()
    stale = evaluate_standard_cpu_resources({**measured(0.1), "captured_at_utc": old})
    assert stale["ready"]
    assert stale["telemetry_fresh"] is False
    assert stale["minimum_available_ram_gib"] is None


def test_versioned_cpu_gguf_profile_is_local_and_has_explicit_cpu_only_settings():
    profile = load_cpu_gguf_profile()
    assert profile["registry_key"] == "gguf-qwen2.5-vl-3b-cpu"
    assert profile["scope"] == {"analysis_mode":"standard", "execution_device":"cpu",
        "research_output":False, "remote_inference":False, "cuda_required":False}
    assert profile["server"]["host"] == "127.0.0.1"
    assert profile["server"]["port"] == 8094
    assert profile["server"]["alias"] == "tavci-qwen2.5-vl-3b-cpu"
    assert profile["server"]["gpu_layers"] == 0
    assert profile["server"]["device"] == profile["server"]["mmproj_device"] == "none"
    assert profile["server"]["mmproj_offload"] is False
    assert profile["server"]["kv_offload"] is False
    assert profile["server"]["parallel"] == 1 and profile["server"]["context_size"] == 2048
    assert profile["server"]["local_only"] is True and profile["server"]["automatic_downloads"] is False
    assert "minimum_available_ram_gib" not in profile["resource_policy"]
    assert profile["resource_policy"]["windows_ram_reserve_gib_informational"] == 3.0
    assert profile["resource_policy"]["reserve_is_admission_gate"] is False
    assert profile["api"]["require_process_owned_listener"] is True
    assert profile["api"]["require_successful_multimodal_smoke_for_analyse"] is False


def test_cpu_gguf_profile_rejects_smoke_as_mandatory_analyse_gate(tmp_path):
    import json
    profile = load_cpu_gguf_profile()
    profile["api"]["require_successful_multimodal_smoke_for_analyse"] = True
    path = tmp_path / "cpu-profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")
    with pytest.raises(ValueError, match="profile is invalid"):
        load_cpu_gguf_profile(path)


def test_cpu_gguf_estimate_uses_actual_weights_plus_provisional_headroom(tmp_path):
    model, projector = tmp_path / "model.gguf", tmp_path / "mmproj.gguf"
    with model.open("wb") as stream:
        stream.truncate(2_000_000_000)
    with projector.open("wb") as stream:
        stream.truncate(800_000_000)
    estimate = estimate_cpu_gguf_working_set(model, projector)
    assert estimate["model_bytes"] == 2_000_000_000
    assert estimate["projector_bytes"] == 800_000_000
    assert estimate["estimated_cpu_working_set_gib"] > estimate["weights_gib"]
    assert estimate["minimum_start_available_ram_gib"] is None
    assert estimate["provisional_estimate_equivalent_ram_gib_informational"] > estimate["estimated_cpu_working_set_gib"]
    assert estimate["provisional_estimate_equivalent_ram_gib_informational"] < 6.0
    assert "provisional" in estimate["estimate_status"]


@pytest.mark.parametrize("ram", [6.755, 6.459, 3.0, 1.94, 0.25])
def test_qwen_prelaunch_ignores_reserve_and_provisional_working_set_estimates(ram):
    result = evaluate_standard_cpu_resources(measured(ram), expected_operation_ram_gib=10.0)
    assert result["ready"]
    assert result["minimum_available_ram_gib"] is None
    assert result["reserve_subtracted_from_available_ram"] is False


def test_loaded_server_below_prelaunch_floor_is_allowed_when_measured_pressure_is_healthy():
    result = evaluate_standard_cpu_request_resources(measured(1.8, rss=3.1), server_process_rss_gib=3.1)
    assert result["ready"]
    assert result["minimum_available_ram_gib"] is None


@pytest.mark.parametrize("field", ["system_commit_used_percent", "system_commit_limit_gib",
                                    "system_commit_available_gib", "windows_memory_load_percent"])
def test_unavailable_pressure_field_does_not_create_an_estimated_ram_blocker(field):
    sample = measured(0.5)
    sample[field] = None
    result = evaluate_standard_cpu_resources(sample)
    assert result["ready"]
    assert result["minimum_available_ram_gib"] is None


def test_critical_commit_or_physical_pressure_blocks_loaded_request():
    assert not evaluate_standard_cpu_request_resources(
        measured(2.0, commit_used=95.0), server_process_rss_gib=2.0)["ready"]
    assert not evaluate_standard_cpu_request_resources(
        measured(2.0, memory_load=95.0), server_process_rss_gib=2.0)["ready"]


@pytest.mark.parametrize(("commit_used", "memory_load", "ready"), [
    (94.99, 94.99, True), (95.0, 60.0, False), (95.01, 60.0, False),
    (60.0, 95.0, False), (60.0, 95.01, False),
])
def test_critical_pressure_cutoff_boundaries(commit_used, memory_load, ready):
    result = evaluate_standard_cpu_request_resources(
        measured(1.5, commit_used=commit_used, memory_load=memory_load), server_process_rss_gib=2.0)
    assert result["ready"] is ready


def test_missing_server_rss_is_diagnostic_and_does_not_reintroduce_ram_floor():
    result = evaluate_standard_cpu_request_resources(measured(0.5), server_process_rss_gib=None)
    assert result["ready"]
    assert result["server_process_rss_gib"] is None
    assert result["minimum_available_ram_gib"] is None
