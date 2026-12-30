from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from src.local_analyse_resource_policy import (
    POLICY_ID, evaluate_request_resources, load_policy, minimum_ram_for_model,
)


def _sample(ram=3.27, vram=6.94, *, gpu=True, captured=None):
    return {
        "host_ram_available_gib": ram,
        "gpu_vram_free_gib": vram,
        "gpu_available": gpu,
        "captured_at_utc": (captured or dt.datetime.now(dt.timezone.utc)).isoformat(),
    }


@pytest.mark.parametrize("ram", [3.00, 3.27, 3.50, 3.77, 3.84])
def test_local_qwen_request_ram_policy_accepts_boundary_and_normal_readings(ram):
    result = evaluate_request_resources(_sample(ram))
    assert result["ready"] is True
    assert result["minimum_available_ram_gib"] == 3.0
    assert result["windows_ram_reserve_gib"] == 3.0
    assert result["reserve_subtracted_from_available_ram"] is False


def test_local_qwen_request_ram_policy_rejects_below_floor():
    result = evaluate_request_resources(_sample(2.99))
    assert result["ready"] is False
    assert any("below the 3.00 GiB" in message for message in result["blockers"])


@pytest.mark.parametrize("snapshot", [
    {"gpu_vram_free_gib": 6, "gpu_available": True},
    {"host_ram_available_gib": "unknown", "gpu_vram_free_gib": 6, "gpu_available": True},
    {"host_ram_available_gib": -0.1, "gpu_vram_free_gib": 6, "gpu_available": True},
    {"host_ram_available_gib": float("nan"), "gpu_vram_free_gib": 6, "gpu_available": True},
])
def test_local_qwen_request_ram_policy_rejects_missing_invalid_and_negative_telemetry(snapshot):
    result = evaluate_request_resources(snapshot)
    assert result["ready"] is False
    assert result["blockers"]


def test_local_qwen_request_ram_policy_rejects_stale_or_future_telemetry():
    now = dt.datetime.now(dt.timezone.utc)
    stale = _sample(captured=now - dt.timedelta(seconds=31))
    future = _sample(captured=now + dt.timedelta(seconds=1))
    assert any("stale or from the future" in x for x in evaluate_request_resources(stale, now=now)["blockers"])
    assert any("stale or from the future" in x for x in evaluate_request_resources(future, now=now)["blockers"])


def test_local_qwen_request_ram_policy_accepts_exact_vram_floor():
    assert evaluate_request_resources(_sample(vram=2.0))["ready"] is True


def test_local_qwen_request_ram_policy_preserves_vram_and_cuda_gates():
    assert not evaluate_request_resources(_sample(vram=1.99))["ready"]
    assert not evaluate_request_resources(_sample(gpu=False))["ready"]


def test_policy_applies_only_to_standard_qwen3b():
    assert load_policy()["policy_id"] == POLICY_ID
    assert minimum_ram_for_model("gguf-qwen2.5-vl-3b") == 3.0
    assert minimum_ram_for_model("gguf-qwen2.5-vl-7b") == 4.0
    assert minimum_ram_for_model("gguf-qwen2.5-vl-3b", application_analysis_mode="engineering_preview") == 4.0
    assert minimum_ram_for_model("gguf-qwen2.5-vl-3b", application_analysis_mode="official_research") == 4.0


def test_experiment_cuda_gate_keeps_four_gib_floor_unless_local_policy_is_explicit():
    from scripts.run_tavci_conditions import _validate_cuda_server_runtime

    class ProviderOnly:
        provider = "llama.cpp-local"
        remote = False

    cfg = {"require_cuda": True, "port": 8091, "context_size": 2048,
           "gpu_layers": 99, "mmproj_offload": True, "parallel": 1,
           "llama_cpp_expected_alias": "tavci-qwen2.5-vl-3b"}
    with pytest.raises(RuntimeError, match="unchanged 4.00 GiB floor"):
        _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": 3.77,
            "gpu_vram_free_gib": 6.94}, cfg, ProviderOnly())
    with pytest.raises(RuntimeError, match="below the local Standard Analyse 3.00 GiB floor"):
        _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": 2.99,
            "gpu_vram_free_gib": 6.94}, cfg, ProviderOnly(),
            local_operational_policy_id=POLICY_ID)
    # At exactly 3.00 GiB, the local RAM admission passes and the next independent
    # provider-identity check is reached; no fake successful runtime evidence is used.
    for ram in (3.00, 3.27, 3.50, 3.77, 3.84):
        with pytest.raises(RuntimeError, match="runtime identity"):
            _validate_cuda_server_runtime({"gpu_available": True, "host_ram_available_gib": ram,
                "gpu_vram_free_gib": 6.94}, cfg, ProviderOnly(),
                local_operational_policy_id=POLICY_ID)


def test_registry_cuda_runtime_admission_uses_explicit_local_policy_override(monkeypatch, tmp_path):
    import src.model_registry as registry
    import src.llama_cpp_backend as backend
    import scripts.run_tavci_conditions as runner

    model = tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector = tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    executable = tmp_path / "llama-server.exe"
    for path in (model, projector, executable):
        path.write_bytes(b"fixture; no executable is launched")
    monkeypatch.setattr(registry, "_listener_process_info", lambda port: {
        "listening": True, "pid": 2345, "host": "127.0.0.1", "port": 8091,
        "executable_path": str(executable), "process_create_time_epoch": 1700000000.0})
    monkeypatch.setattr(registry.LlamaCppVLM, "available", lambda self: (True, ""))
    monkeypatch.setattr(registry.LlamaCppVLM, "unload", lambda self: None)
    monkeypatch.setattr(backend, "local_resource_snapshot", lambda: _sample(3.77))
    monkeypatch.setattr(registry, "local_resource_snapshot", lambda: _sample(3.77))
    monkeypatch.setenv("EAIC_LLAMA_SERVER_ATTESTATION", str(tmp_path / "not-read-by-test.runtime.json"))
    captured = {}
    def fake_validate(snapshot, config, generator, **kwargs):
        captured.update(snapshot=dict(snapshot), config=dict(config), kwargs=kwargs)
        return {"cuda": "mocked validation only"}
    monkeypatch.setattr(runner, "_validate_cuda_server_runtime", fake_validate)
    result = registry._inspect_qwen3b_runtime(
        registry.GGUF_PROFILES["qwen2.5-vl-3b"], executable, model, projector)
    assert result["ready"] is True
    assert captured["snapshot"]["host_ram_available_gib"] == 3.77
    assert captured["config"]["minimum_available_ram_gib"] == 3.0
    assert captured["kwargs"]["local_operational_policy_id"] == POLICY_ID


def _standard_server(tmp_path):
    from src.llama_cpp_backend import LlamaCppServer, LlamaCppVLM
    model = tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector = tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    return (LlamaCppServer(tmp_path / "llama-server.exe", model, projector,
            port=8091, context_size=2048, gpu_layers=99, mmproj_offload=True,
            parallel=1, alias="tavci-qwen2.5-vl-3b"), LlamaCppVLM)


def test_local_qwen_request_is_refused_below_three_before_network(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    server, adapter_type = _standard_server(tmp_path)
    vlm = adapter_type(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    monkeypatch.setattr(backend, "local_resource_snapshot", lambda: _sample(2.99))
    calls = []
    monkeypatch.setattr(backend.urllib.request, "urlopen", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(Exception, match="below the 3.00 GiB"):
        vlm.generate([Image.new("RGB", (4, 4))], "describe")
    assert calls == []
    assert server.last_request_resource_telemetry["request_status"] == "rejected_preflight"
    assert "after_request" in server.last_request_resource_telemetry
    assert "after_request" in server.last_request_resource_telemetry
    assert not server.inference_request_lock.locked()


def test_local_qwen_request_samples_before_and_after_and_sends_one_request(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    server, adapter_type = _standard_server(tmp_path)
    vlm = adapter_type(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    vlm.available = lambda: (True, "")
    snapshots = iter([_sample(3.27), _sample(3.27), _sample(3.20)])
    monkeypatch.setattr(backend, "local_resource_snapshot", lambda: next(snapshots))
    monkeypatch.setattr(backend, "_listener_process_info", lambda port: {"port": port})
    calls = []
    body = json.dumps({"choices": [{"message": {"content": "a test caption"}}]}).encode()
    def fake_urlopen(request, timeout):
        calls.append((request, timeout))
        return io.BytesIO(body)
    monkeypatch.setattr(backend.urllib.request, "urlopen", fake_urlopen)
    response = vlm.generate([Image.new("RGB", (4, 4))], "describe")
    assert response.text == "a test caption"
    assert len(calls) == 1
    telemetry = server.last_request_resource_telemetry
    assert telemetry["policy_id"] == POLICY_ID
    assert telemetry["request_status"] == "success"
    assert telemetry["before_request"]["check"]["ready"] is True
    assert telemetry["immediately_before_request"]["check"]["ready"] is True
    assert telemetry["after_request"]["host_ram_available_gib"] == 3.20
    assert not server.inference_request_lock.locked()


def test_local_qwen_rejects_concurrent_inference_without_retry(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    server, adapter_type = _standard_server(tmp_path)
    vlm = adapter_type(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    assert server.inference_request_lock.acquire(blocking=False)
    calls = []
    monkeypatch.setattr(backend.urllib.request, "urlopen", lambda *a, **k: calls.append((a, k)))
    try:
        with pytest.raises(Exception, match="single in-flight inference slot"):
            vlm.generate([], "describe")
    finally:
        server.inference_request_lock.release()
    assert calls == []


def test_local_qwen_backend_failure_is_not_retried_and_is_recorded(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    server, adapter_type = _standard_server(tmp_path)
    vlm = adapter_type(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    vlm.available = lambda: (True, "")
    snapshots = iter([_sample(), _sample(), _sample()])
    monkeypatch.setattr(backend, "local_resource_snapshot", lambda: next(snapshots))
    calls = []
    def fail_once(*args, **kwargs):
        calls.append(True)
        raise TimeoutError("synthetic timeout")
    monkeypatch.setattr(backend.urllib.request, "urlopen", fail_once)
    with pytest.raises(Exception, match="llama.cpp local inference failed"):
        vlm.generate([], "describe")
    assert len(calls) == 1
    assert server.last_request_resource_telemetry["request_status"] == "failed_no_retry"
    assert not server.inference_request_lock.locked()

