import io
import json
import threading
import time
import socket
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from src.llama_cpp_backend import (GGUF_PROFILES, LlamaCppServer, LlamaCppVLM, HOST,
                                   _process_resource_usage, qwen_readiness_artifact_signature)


def _free_port():
    with socket.socket() as probe:
        probe.bind((HOST, 0))
        return probe.getsockname()[1]


def test_profiles_aliases_and_families():
    assert set(GGUF_PROFILES)=={"smolvlm","qwen2.5-vl-3b","qwen2.5-vl-7b","qwen2.5-vl-3b-cpu"}
    assert len({p.alias for p in GGUF_PROFILES.values()})==4
    assert GGUF_PROFILES["smolvlm"].family=="smolvlm"
    assert GGUF_PROFILES["qwen2.5-vl-3b"].family==GGUF_PROFILES["qwen2.5-vl-7b"].family
    assert GGUF_PROFILES["qwen2.5-vl-7b"].experimental
    assert all(p.original_revision and p.gguf_repo and p.model_file and p.mmproj_file for p in GGUF_PROFILES.values())
    qwen3=GGUF_PROFILES["qwen2.5-vl-3b"]
    assert (qwen3.gpu_layers,qwen3.mmproj_offload,qwen3.parallel,qwen3.context_size)==(99,True,1,2048)
    qwen7=GGUF_PROFILES["qwen2.5-vl-7b"]
    assert (qwen7.gpu_layers,qwen7.mmproj_offload,qwen7.parallel)==(12,False,1)
    cpu = GGUF_PROFILES["qwen2.5-vl-3b-cpu"]
    assert (cpu.execution_mode, cpu.server_port, cpu.gpu_layers, cpu.mmproj_offload,
            cpu.device, cpu.mmproj_device, cpu.kv_offload, cpu.parallel) == (
                "cpu", 8094, 0, False, "none", "none", False, 1)


def test_pinned_qwen3b_resource_profile_applies_on_dedicated_application_port(tmp_path):
    profile = GGUF_PROFILES["qwen2.5-vl-3b"]
    server = LlamaCppServer(tmp_path / "llama-server.exe",
        tmp_path / profile.model_file, tmp_path / profile.mmproj_file,
        port=8093, context_size=profile.context_size, gpu_layers=profile.gpu_layers,
        mmproj_offload=profile.mmproj_offload, parallel=profile.parallel, alias=profile.alias)
    assert server._is_qwen3b_launch_profile() is True
    assert server._is_approved_qwen3b_profile() is False
    assert server.port == 8093 and server.base_url == "http://127.0.0.1:8093"

def test_projector_quantization_matches_profile_filename_and_example_manifest():
    manifest=json.loads((Path(__file__).resolve().parents[1]/'configs'/'gguf_models.example.json').read_text())['models']
    for key, profile in GGUF_PROFILES.items():
        suffix=profile.mmproj_file.removesuffix('.gguf').rsplit('-',1)[-1]
        assert profile.projector_quantization == suffix
        if key in manifest:
            assert manifest[key]['projector_quantization'] == suffix


def test_standard_cpu_qwen_profile_command_is_explicitly_cpu_only():
    from src.standard_cpu_policy import load_cpu_gguf_profile, resolve_cpu_gguf_server_executable
    from src.llama_cpp_backend import local_cpu_resource_snapshot
    from src.standard_cpu_policy import CPU_GGUF_PROFILE_PATH
    data = load_cpu_gguf_profile(CPU_GGUF_PROFILE_PATH)
    root = Path(__file__).resolve().parents[1]
    profile = GGUF_PROFILES["qwen2.5-vl-3b-cpu"]
    server = LlamaCppServer(resolve_cpu_gguf_server_executable(data),
        root / data["assets"]["model_path"], root / data["assets"]["projector_path"],
        port=profile.server_port, context_size=profile.context_size, gpu_layers=0,
        mmproj_offload=False, parallel=1, alias=profile.alias, execution_mode="cpu",
        device="none", mmproj_device="none", kv_offload=False,
        threads=data["server"]["threads"], batch_size=data["server"]["batch_size"],
        ubatch_size=data["server"]["ubatch_size"])
    command = server.command()
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert command[command.index("--port") + 1] == "8094"
    assert command[command.index("--alias") + 1] == "tavci-qwen2.5-vl-3b-cpu"
    assert command[command.index("--n-gpu-layers") + 1] == "0"
    assert command[command.index("--device") + 1] == "none"
    assert command[command.index("--mmproj-device") + 1] == "none"
    assert "--no-mmproj-offload" in command and "--no-kv-offload" in command
    assert "--mmproj-offload" not in command and command[command.index("--parallel") + 1] == "1"
    assert not local_cpu_resource_snapshot()["gpu_available"]


def test_windows_memory_api_failure_exposes_concise_error_code(monkeypatch):
    import src.llama_cpp_backend as backend
    class FailedKernel:
        @staticmethod
        def GlobalMemoryStatusEx(_status):
            return 0
    monkeypatch.setattr(backend.os, "name", "nt")
    monkeypatch.setattr(backend.ctypes, "WinDLL", lambda *args, **kwargs: FailedKernel())
    monkeypatch.setattr(backend.ctypes, "get_last_error", lambda: 5)
    snapshot = backend.local_cpu_resource_snapshot()
    assert snapshot["windows_memory_telemetry_winerror"] == 5
    assert snapshot["windows_memory_telemetry_error"] == "GlobalMemoryStatusEx failed (Windows error 5)"
    assert snapshot["system_commit_limit_gib"] is None


def test_standard_cpu_adapter_never_adopts_an_unknown_listener(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    server.process = Mock(pid=1, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1, "process_create_time_epoch": 1.0}
    server._leases += 1
    adapter.attach_existing_server = True
    monkeypatch.setattr(backend, "_listener_process_info", lambda port: {
        "port":port, "listening":True, "pid":9876,
        "process_create_time_epoch":123.0, "executable_path":"C:\\external\\llama-server.exe",
        "cmdline":["llama-server.exe", "--device", "none"]})
    available, reason = adapter.available()
    assert not available
    assert "exact owned process" in reason
    adapter.unload()
    assert server.process.poll() is None


def test_standard_cpu_qwen_analysis_request_does_not_require_smoke_receipt(tmp_path, monkeypatch):
    import json
    import src.llama_cpp_backend as backend

    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    server.process = Mock(pid=1234, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1234, "process_create_time_epoch": 12.0}
    server.cpu_endpoint_readiness = Mock(return_value={"ready": True, "alias": server.alias})
    server.last_successful_cpu_image_smoke = None
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    # Model the application's separate session lease so adapter cleanup cannot
    # stop the externally controlled fixture process.
    server._leases += 1
    snapshot = {"host_ram_total_gib": 13.7, "host_ram_available_gib": 2.5,
                "process_rss_gib": 0.5, "gpu_available": False,
                "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
                "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
                "server_process_rss_gib":2.0,
                "gpu_vram_free_gib": None, "gpu_vram_total_gib": None,
                "captured_at_utc": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc).isoformat()}
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(snapshot))

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return json.dumps({"choices": [{"message": {"content": "A blue square."}}]}).encode()

    requests = []
    def urlopen(request, timeout=0):
        requests.append(request)
        return Response()
    monkeypatch.setattr(backend.urllib.request, "urlopen", urlopen)

    response = adapter.generate([Image.new("RGB", (8, 8), "blue")],
                                "Describe the visible shapes.", purpose="analysis")
    assert response.text == "A blue square."
    assert len(requests) == 1
    assert "/v1/chat/completions" in requests[0].full_url
    assert server.cpu_endpoint_readiness.called
    assert server.last_successful_cpu_image_smoke is None
    assert server.last_request_resource_telemetry["request_status"] == "success"
    adapter.unload()
    assert server.process.poll() is None


def test_standard_cpu_structured_extraction_sends_text_only_request(tmp_path, monkeypatch):
    import datetime
    import src.llama_cpp_backend as backend

    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    server.process = Mock(pid=1234, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1234, "process_create_time_epoch": 12.0}
    server.cpu_endpoint_readiness = Mock(return_value={"ready": True, "alias": server.alias})
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    server._leases += 1
    snapshot = {"host_ram_total_gib": 13.7, "host_ram_available_gib": 5.0,
        "process_rss_gib": 0.5, "gpu_available": False,
        "system_commit_limit_gib": 16.0, "system_commit_available_gib": 8.0,
        "system_commit_used_percent": 50.0, "windows_memory_load_percent": 60.0,
        "server_process_rss_gib": 2.0,
        "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(snapshot))

    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return json.dumps({"choices": [{"message": {"content": '{"captions": []}'}}]}).encode()

    requests = []
    def urlopen(request, timeout=0):
        requests.append((request, timeout))
        return Response()
    monkeypatch.setattr(backend.urllib.request, "urlopen", urlopen)

    response = adapter.generate([], "Extract typed claims from these captions.", json_mode=True,
        max_tokens=128, purpose="development_structured_claim_extraction")
    payload = json.loads(requests[0][0].data)
    content = payload["messages"][-1]["content"]
    assert response.text == '{"captions": []}'
    assert len(requests) == 1 and requests[0][1] == adapter.timeout
    assert payload["model"] == server.alias
    assert content == [{"type": "text", "text": "Extract typed claims from these captions. Return only valid JSON."}]
    assert server.last_request_resource_telemetry["request_status"] == "success"
    adapter.unload()
    assert server.process.poll() is None


@pytest.mark.parametrize("purpose", ["analysis", "classify", "development_structured_claim_extraction"])
def test_standard_cpu_operation_rejects_wrong_image_cardinality_before_request(tmp_path, monkeypatch, purpose):
    import datetime
    import src.llama_cpp_backend as backend
    from src.vision_types import VLMUnavailable

    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    server.process = Mock(pid=1234, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1234, "process_create_time_epoch": 12.0}
    server.cpu_endpoint_readiness = Mock(return_value={"ready": True, "alias": server.alias})
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    server._leases += 1
    snapshot = {"host_ram_total_gib": 13.7, "host_ram_available_gib": 5.0,
        "process_rss_gib": 0.5, "gpu_available": False,
        "system_commit_limit_gib": 16.0, "system_commit_available_gib": 8.0,
        "system_commit_used_percent": 50.0, "windows_memory_load_percent": 60.0,
        "server_process_rss_gib": 2.0,
        "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(snapshot))
    monkeypatch.setattr(backend.urllib.request, "urlopen", lambda *a, **k:
        (_ for _ in ()).throw(AssertionError("invalid image cardinality must fail before HTTP")))

    wrong_images = [] if purpose != "development_structured_claim_extraction" else [Image.new("RGB", (8, 8))]
    with pytest.raises(VLMUnavailable, match="requires (no image|exactly one image)"):
        adapter.generate(wrong_images, "test", purpose=purpose)
    assert server.last_request_resource_telemetry["request_status"] == "rejected_preflight"
    adapter.unload()


def test_standard_cpu_rejects_multi_image_visual_operation(tmp_path, monkeypatch):
    from src.vision_types import VLMUnavailable
    import src.llama_cpp_backend as backend
    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    server.process = Mock(pid=1234, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1234, "process_create_time_epoch": 12.0}
    server.cpu_endpoint_readiness = Mock(return_value={"ready": True, "alias": server.alias})
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    server._leases += 1
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: {
        "host_ram_total_gib": 13.7, "host_ram_available_gib": 5.0, "process_rss_gib": 0.5,
        "gpu_available": False, "system_commit_limit_gib": 16.0, "system_commit_available_gib": 8.0,
        "system_commit_used_percent": 50.0, "windows_memory_load_percent": 60.0,
        "server_process_rss_gib": 2.0,
        "captured_at_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()})
    with pytest.raises(VLMUnavailable, match="received 2"):
        adapter.generate([Image.new("RGB", (8, 8)), Image.new("RGB", (8, 8))], "test", purpose="analysis")
    adapter.unload()


def test_standard_cpu_http_error_body_is_preserved_without_logging_request_body(tmp_path, monkeypatch):
    import datetime
    import src.llama_cpp_backend as backend
    from src.vision_types import VLMUnavailable

    server = LlamaCppServer(tmp_path / "server.exe", tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf",
        tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        port=8094, alias="tavci-qwen2.5-vl-3b-cpu", context_size=2048, gpu_layers=0,
        mmproj_offload=False, parallel=1, execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    server.process = Mock(pid=1234, poll=Mock(return_value=None))
    server.process_identity = {"pid": 1234, "process_create_time_epoch": 12.0}
    server.cpu_endpoint_readiness = Mock(return_value={"ready": True, "alias": server.alias})
    adapter = LlamaCppVLM(server, "Qwen/Qwen2.5-VL-3B-Instruct")
    server._leases += 1
    snapshot = {"host_ram_total_gib": 13.7, "host_ram_available_gib": 5.0,
        "process_rss_gib": 0.5, "gpu_available": False,
        "system_commit_limit_gib": 16.0, "system_commit_available_gib": 8.0,
        "system_commit_used_percent": 50.0, "windows_memory_load_percent": 60.0,
        "server_process_rss_gib": 2.0,
        "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(snapshot))
    def http_error(request, timeout=0):
        return (_ for _ in ()).throw(backend.urllib.error.HTTPError(
            request.full_url, 400, "Bad Request", {}, io.BytesIO(b'{"error":"task routing payload rejected"}')))
    monkeypatch.setattr(backend.urllib.request, "urlopen", http_error)
    with pytest.raises(VLMUnavailable, match=r"HTTP 400.*task routing payload rejected"):
        adapter.generate([Image.new("RGB", (8, 8))], "classify", purpose="classify")
    assert server.last_request_resource_telemetry["http_status"] == 400
    assert "task routing payload rejected" in server.last_request_resource_telemetry["http_error_body"]
    assert "base64" not in server.last_request_resource_telemetry["http_error_body"]
    adapter.unload()


@pytest.mark.parametrize("available_ram", [6.755, 6.459, 3.0])
def test_standard_cpu_server_does_not_add_provisional_estimate_to_start_floor(tmp_path, monkeypatch, available_ram):
    import src.llama_cpp_backend as backend
    import src.standard_cpu_policy as cpu_policy
    exe = tmp_path / "llama-server.exe"
    model = tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector = tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    for path in (exe, model, projector):
        path.write_bytes(b"GGUF" if path != exe else b"binary")
    for path in (model, projector):
        with path.open("ab") as stream: stream.truncate(1_000_001)
    server = LlamaCppServer(exe, model, projector, port=8094, context_size=2048,
        gpu_layers=0, mmproj_offload=False, parallel=1,
        alias="tavci-qwen2.5-vl-3b-cpu", execution_mode="cpu", device="none",
        mmproj_device="none", kv_offload=False)
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_executable", lambda *a, **k: {"ready":True})
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_assets", lambda *a, **k: {"ready":True})
    monkeypatch.setattr(cpu_policy, "estimate_cpu_gguf_working_set", lambda *a, **k: {
        "estimated_cpu_working_set_gib":3.384, "minimum_start_available_ram_gib":6.884})
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: {
        "host_ram_available_gib":available_ram, "system_commit_limit_gib":16.0,
        "system_commit_available_gib":8.0,"system_commit_used_percent":50.0,
        "windows_memory_load_percent":60.0,"captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()})
    monkeypatch.setattr(backend.subprocess, "Popen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("sentinel after successful preflight")))
    with pytest.raises(RuntimeError, match="sentinel after successful preflight"):
        server.start()
    assert server.process is None


def test_standard_cpu_server_does_not_block_on_low_ram_or_model_estimate(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    import src.standard_cpu_policy as cpu_policy
    exe = tmp_path / "server.exe"
    model = tmp_path / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector = tmp_path / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    exe.write_bytes(b"binary"); model.write_bytes(b"GGUF"); projector.write_bytes(b"GGUF")
    for path in (model, projector):
        with path.open("ab") as stream: stream.truncate(1_000_001)
    server = LlamaCppServer(exe, model, projector, port=8094, context_size=2048,
        gpu_layers=0, mmproj_offload=False, parallel=1, alias="tavci-qwen2.5-vl-3b-cpu",
        execution_mode="cpu", device="none", mmproj_device="none", kv_offload=False)
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_executable", lambda *a, **k: {"ready":True})
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_assets", lambda *a, **k: {"ready":True})
    monkeypatch.setattr(cpu_policy, "estimate_cpu_gguf_working_set", lambda *a, **k: {
        "estimated_cpu_working_set_gib":10.0,"minimum_start_available_ram_gib":3.0})
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda *a, **k: {
        "host_ram_available_gib":2.99,"system_commit_limit_gib":16.0,
        "system_commit_available_gib":8.0,"system_commit_used_percent":50.0,
        "windows_memory_load_percent":60.0,"captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()})
    monkeypatch.setattr(backend.subprocess, "Popen",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("sentinel after successful pressure preflight")))
    with pytest.raises(RuntimeError, match="sentinel after successful pressure preflight"):
        server.start()
    assert server.process is None


def test_server_resource_telemetry_keeps_unavailable_values_unknown(monkeypatch):
    assert _process_resource_usage(None) == (None, None)
    import psutil
    import src.llama_cpp_backend as backend
    monkeypatch.setattr(psutil, "Process", lambda pid: Mock(memory_info=Mock(return_value=Mock(rss=2 ** 30))))
    monkeypatch.setattr(backend.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **k: Mock(stdout="123, 4096\n"))
    assert _process_resource_usage(123) == (2 ** 30, 4096)
    assert _process_resource_usage(456) == (2 ** 30, None)


def test_qwen_readiness_signature_invalidates_on_asset_sidecar_and_attested_log_changes(tmp_path):
    assets = []
    for name in ("model.gguf", "mmproj.gguf", "llama-server.exe", "manifest.json"):
        path = tmp_path / name
        path.write_bytes(name.encode("ascii"))
        assets.append(path)

    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    logs_dir = tmp_path / "external-logs"
    logs_dir.mkdir()
    stdout_log = logs_dir / "startup.stdout.log"
    stderr_log = logs_dir / "startup.stderr.log"
    stdout_log.write_text("server started\n", encoding="utf-8")
    stderr_log.write_text("CUDA backend initialized\n", encoding="utf-8")
    sidecar = runtime_dir / "llama-qwen3b-test.runtime.json"
    sidecar.write_text(json.dumps({"stdout_log": str(stdout_log), "stderr_log": str(stderr_log)}),
                       encoding="utf-8")

    initial = qwen_readiness_artifact_signature(assets, runtime_dir)
    assert qwen_readiness_artifact_signature(assets, runtime_dir) == initial

    # CUDA evidence may be appended after an initial cached readiness check.
    with stderr_log.open("a", encoding="utf-8") as stream:
        stream.write("offloaded 20 layers to GPU\n")
    after_log_change = qwen_readiness_artifact_signature(assets, runtime_dir)
    assert after_log_change != initial

    with assets[0].open("ab") as stream:
        stream.write(b"changed")
    after_asset_change = qwen_readiness_artifact_signature(assets, runtime_dir)
    assert after_asset_change != after_log_change

    sidecar.write_text(json.dumps({"stdout_log": str(stdout_log), "stderr_log": str(stderr_log),
                                   "pid": 456}), encoding="utf-8")
    after_sidecar_change = qwen_readiness_artifact_signature(assets, runtime_dir)
    assert after_sidecar_change != after_asset_change


def _files(tmp_path):
    exe=tmp_path/'llama-server.exe'; exe.write_bytes(b'x')
    model=tmp_path/'model.gguf'; model.write_bytes(b'GGUF'+b'x'*1_000_000)
    mm=tmp_path/'mmproj.gguf'; mm.write_bytes(b'GGUF'+b'x'*1_000_000)
    return exe,model,mm


def test_command_is_loopback_validates_files_and_alias(tmp_path):
    exe,m,mm=_files(tmp_path); s=LlamaCppServer(exe,m,mm,alias='tavci-test',port=_free_port())
    cmd=s.command()
    assert cmd[cmd.index('--host')+1]==HOST=='127.0.0.1'
    assert cmd[cmd.index('--alias')+1]=='tavci-test'
    with pytest.raises(ValueError): LlamaCppServer(exe,m,mm,port=70000).command()
    with pytest.raises(ValueError,match="parallelism"): LlamaCppServer(exe,m,mm,parallel=0).command()
    mm.write_bytes(b'bad!'+b'x'*1_000_000)
    with pytest.raises(ValueError,match='GGUF'): s.command()


@pytest.mark.parametrize("offload,expected,opposite",[
    (True,"--mmproj-offload","--no-mmproj-offload"),
    (False,"--no-mmproj-offload","--mmproj-offload"),
])
def test_command_explicit_projector_offload_and_parallelism(tmp_path,offload,expected,opposite):
    exe,m,mm=_files(tmp_path)
    cmd=LlamaCppServer(exe,m,mm,mmproj_offload=offload,parallel=1,gpu_layers=99,port=_free_port()).command()
    assert expected in cmd and opposite not in cmd
    assert cmd[cmd.index("--parallel")+1]=="1"
    assert cmd[cmd.index("--n-gpu-layers")+1]=="99"
    assert cmd[cmd.index("--host")+1]=="127.0.0.1"


def test_diagnostic_logging_is_opt_in_and_uses_verified_build_flag(tmp_path):
    exe, model, mmproj = _files(tmp_path)
    normal = LlamaCppServer(exe, model, mmproj, port=_free_port()).command()
    diagnostic = LlamaCppServer(exe, model, mmproj, port=_free_port(), diagnostic_logging=True).command()
    assert "-lv" not in normal and "--verbose" not in normal
    assert diagnostic[-2:] == ["-lv", "5"]


def test_missing_paths_fail(tmp_path):
    with pytest.raises(FileNotFoundError): LlamaCppServer(tmp_path/'missing',tmp_path/'m',tmp_path/'p').command()


def test_adapter_sends_alias_images_and_json_mode(monkeypatch,tmp_path):
    exe,m,mm=_files(tmp_path); s=LlamaCppServer(exe,m,mm,alias='tavci-smoke')
    s.process=Mock(); s.process.poll.return_value=None
    class Resp:
        status=200
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def __init__(self,data): self.data=data
        def read(self): return json.dumps(self.data).encode()
    seen=[]
    def urlopen(req,timeout=1):
        if isinstance(req,str) and req.endswith('/health'): return Resp({"status":"ok"})
        if isinstance(req,str): return Resp({"data":[{"id":"tavci-smoke"}]})
        payload=json.loads(req.data); seen.append((payload,timeout))
        return Resp({"choices":[{"message":{"content":"ok"}}]})
    monkeypatch.setattr('src.llama_cpp_backend.urllib.request.urlopen',urlopen)
    v=LlamaCppVLM(s,'Qwen/Qwen2.5-VL-3B-Instruct')
    # health and identity are checked before each generation
    result=v.generate([Image.new('RGB',(16,12))], 'inspect', system='sys', max_tokens=23,
                      temperature=.2,json_mode=True)
    payload=seen[-1][0]
    assert result.model_id=='Qwen/Qwen2.5-VL-3B-Instruct' and result.family=='qwen2.5-vl'
    assert payload['model']=='tavci-smoke' and payload['max_tokens']==23 and payload['response_format']=={'type':'json_object'}
    assert payload['messages'][0]['content']=='sys'
    assert payload['messages'][1]['content'][1]['type']=='image_url'
    assert result.remote is False and result.simulated is False


def test_external_attached_server_description_preserves_pid_profile_and_manifest_hashes(monkeypatch, tmp_path):
    import src.llama_cpp_backend as backend
    exe,m,mm=_files(tmp_path)
    server=LlamaCppServer(exe,m,mm,alias='tavci-qwen2.5-vl-3b',port=19095,
                          gpu_layers=99,mmproj_offload=True,parallel=1)
    vlm=LlamaCppVLM(server,'Qwen/Qwen2.5-VL-3B-Instruct',family='qwen2.5-vl')
    vlm.attach_existing_server=True
    class Response:
        status=200
        def __init__(self,data): self.data=data
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return json.dumps(self.data).encode()
    monkeypatch.setattr(backend.urllib.request,'urlopen',lambda uri,**kwargs:
                        Response({"status":"ok"}) if uri.endswith('/health') else Response({"data":[{"id":server.alias}]}))
    monkeypatch.setattr(backend,'_listener_process_info',lambda port:{
        "pid":21236,"executable_path":"C:/local/llama-server.exe","rss_gib":2.3,"gpu_memory_mib":5100})
    monkeypatch.setattr(backend,'_manifest_file_record',lambda path:{
        "recorded_sha256":"a"*64,"integrity_verified":True,"trusted_digest_matched":True})
    description=vlm.describe()["backend_process"]
    assert description["pid"]==21236 and description["running"] is True
    assert description["owned_by_this_process"] is False
    assert description["executable_path"]=="C:/local/llama-server.exe"
    assert description["launch_profile"]=={"host":"127.0.0.1","port":19095,"alias":server.alias,
        "model_path":str(m),"projector_path":str(mm),"context_size":2048,
        "gpu_layers_requested":99,"mmproj_offload_requested":True,"parallel":1,
        "diagnostic_logging":False}
    assert description["model_file"]["recorded_sha256"]=="a"*64
    assert description["projector_file"]["integrity_verified"] is True
    vlm.unload()


def test_healthy_external_server_reports_why_pid_is_unavailable(monkeypatch, tmp_path):
    import src.llama_cpp_backend as backend
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm,alias='healthy-no-pid',port=19097)
    vlm=LlamaCppVLM(server,'local-model',family='local-family'); vlm.attach_existing_server=True
    class Response:
        status=200
        def __init__(self,data): self.data=data
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return json.dumps(self.data).encode()
    monkeypatch.setattr(backend.urllib.request,'urlopen',lambda uri,**kwargs:
                        Response({"status":"ok"}) if uri.endswith('/health') else Response({"data":[{"id":server.alias}]}))
    monkeypatch.setattr(backend,'_listener_process_info',lambda port:{"pid":None,"executable_path":None,
        "rss_gib":None,"gpu_memory_mib":None})
    backend_process=vlm.describe()["backend_process"]
    assert backend_process["running"] is True and backend_process["pid"] is None
    assert "PID unavailable" in backend_process["pid_note"]
    vlm.unload()


def test_stopped_server_keeps_last_inference_pid_without_claiming_it_is_running(tmp_path):
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm,alias='stopped-snapshot',port=19098)
    vlm=LlamaCppVLM(server,'local-model',family='local-family')
    vlm.last_inference_process={"pid":21236,"executable_path":"llama-server.exe","rss_gib":2.0,
                                "gpu_memory_mib":5000,"captured_at_utc":"2026-11-16T12:00:00+00:00"}
    backend_process=vlm.describe()["backend_process"]
    assert backend_process["pid"]==21236 and backend_process["running"] is False
    assert "last successful inference" in backend_process["pid_note"]
    assert "successful inference" in backend_process["availability_note"]
    vlm.unload()


def test_listener_identity_requires_direct_ipv4_loopback_and_captures_creation_time(monkeypatch):
    import types
    import psutil
    import src.llama_cpp_backend as backend
    connections = [
        types.SimpleNamespace(status=psutil.CONN_LISTEN, pid=101,
                              laddr=types.SimpleNamespace(ip="0.0.0.0", port=8091)),
        types.SimpleNamespace(status=psutil.CONN_LISTEN, pid=102,
                              laddr=types.SimpleNamespace(ip="::1", port=8091)),
        types.SimpleNamespace(status=psutil.CONN_LISTEN, pid=103,
                              laddr=types.SimpleNamespace(ip="127.0.0.1", port=8091)),
    ]
    class FakeProcess:
        def __init__(self, pid): self.pid = pid
        def exe(self): return f"C:/bin/server-{self.pid}.exe"
        def create_time(self): return 1700000000.0 + self.pid
        def memory_info(self): return types.SimpleNamespace(rss=1024**3)
    monkeypatch.setattr(psutil, "net_connections", lambda kind: connections)
    monkeypatch.setattr(psutil, "Process", FakeProcess)
    monkeypatch.setattr(backend.shutil, "which", lambda name: None)
    info = backend._listener_process_info(8091)
    assert info["listening"] is True and info["host"] == "127.0.0.1"
    assert info["port"] == 8091 and info["pid"] == 103
    assert info["executable_path"] == "C:/bin/server-103.exe"
    assert info["process_create_time_epoch"] == 1700000103.0
    assert info["inspection_status"] == "available"


def test_server_executable_resolution_uses_path_only_for_bare_name(tmp_path, monkeypatch):
    import src.llama_cpp_backend as backend
    candidate = tmp_path / "llama-server.exe"
    candidate.write_bytes(b"mock executable")
    monkeypatch.setattr(backend.shutil, "which", lambda value: str(candidate) if value == "llama-server.exe" else None)
    assert backend.resolve_llama_server_executable("llama-server.exe") == candidate.resolve()
    missing_explicit = tmp_path / "missing" / "llama-server.exe"
    assert backend.resolve_llama_server_executable(missing_explicit) == missing_explicit.resolve()


def test_listener_presence_is_retained_when_pid_is_missing_or_records_are_ambiguous(monkeypatch):
    import types
    import psutil
    import src.llama_cpp_backend as backend
    no_pid = types.SimpleNamespace(status=psutil.CONN_LISTEN, pid=None,
                                   laddr=types.SimpleNamespace(ip="127.0.0.1", port=8091))
    monkeypatch.setattr(psutil, "net_connections", lambda kind: [no_pid])
    unknown = backend._listener_process_info(8091)
    assert unknown["listening"] and unknown["pid"] is None
    assert unknown["inspection_status"] == "available"

    duplicate = types.SimpleNamespace(status=psutil.CONN_LISTEN, pid=104,
                                      laddr=types.SimpleNamespace(ip="127.0.0.1", port=8091))
    monkeypatch.setattr(psutil, "net_connections", lambda kind: [no_pid, duplicate])
    ambiguous = backend._listener_process_info(8091)
    assert ambiguous["listening"] and ambiguous["identity_ambiguous"]
    assert ambiguous["pid"] is None


def test_session_server_lease_requires_exact_server_and_profile(tmp_path):
    import src.llama_cpp_backend as backend
    exe, model, projector = _files(tmp_path)
    server = LlamaCppServer(exe, model, projector, alias="lease-test")
    other = LlamaCppServer(exe, model, projector, alias="other-test")
    session = {}
    token, created = backend.ensure_session_server_lease(session, server, "gguf-qwen2.5-vl-3b")
    assert created and token == session["tavci_ui_server_lease"]
    assert backend.session_owns_server_lease(session, server, "gguf-qwen2.5-vl-3b")
    assert not backend.session_owns_server_lease(session, other, "gguf-qwen2.5-vl-3b")
    assert not backend.session_owns_server_lease(session, server, "different-profile")
    backend.release_session_server_lease(session)
    assert not backend.session_owns_server_lease(session, server, "gguf-qwen2.5-vl-3b")


def test_successful_external_inference_records_process_snapshot(monkeypatch,tmp_path):
    import src.llama_cpp_backend as backend
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm,alias='snapshot',port=19096)
    server.process=Mock(); server.process.poll.return_value=None
    vlm=LlamaCppVLM(server,'local-model',family='local-family')
    class Response:
        status=200
        def __init__(self,data): self.data=data
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return json.dumps(self.data).encode()
    def open_url(request,*args,**kwargs):
        if isinstance(request,str) and request.endswith('/health'):
            return Response({"status":"ok"})
        if isinstance(request,str) and request.endswith('/v1/models'):
            return Response({"data":[{"id":"snapshot"}]})
        return Response({"choices":[{"message":{"content":"ok"}}]})
    monkeypatch.setattr(backend.urllib.request,'urlopen',open_url)
    monkeypatch.setattr(backend,'_listener_process_info',lambda port:{"pid":21236,"executable_path":"llama-server.exe",
        "rss_gib":2.0,"gpu_memory_mib":5000})
    response=vlm.generate([],"test")
    assert response.text=="ok" and response.remote is False and response.simulated is False
    assert vlm.last_inference_process["pid"]==21236
    assert vlm.last_inference_process["alias"]=="snapshot"
    assert vlm.last_inference_process["captured_at_utc"]


def test_server_unavailable_is_reported(tmp_path):
    exe,m,mm=_files(tmp_path); v=LlamaCppVLM(LlamaCppServer(exe,m,mm),'SmolVLM')
    with pytest.raises(Exception,match='not running'): v.generate([], 'hello')


def test_unload_stops_server_and_is_idempotent(tmp_path):
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm)
    proc=Mock(); proc.poll.return_value=None; server.process=proc
    vlm=LlamaCppVLM(server,'Qwen/Qwen2.5-VL-3B-Instruct',family='qwen2.5-vl')
    vlm.unload(); vlm.unload()
    proc.terminate.assert_called_once(); proc.wait.assert_called_once()
    assert server.process is None and not server.status()['running']


def test_shared_server_leases_stop_only_after_last_adapter(tmp_path):
    from src.llama_cpp_backend import shared_server, _SERVER_POOL
    _SERVER_POOL.clear()
    exe,m,mm=_files(tmp_path)
    a=shared_server(exe,m,mm,alias='lease-test',port=19091)
    b=shared_server(exe,m,mm,alias='lease-test',port=19091)
    assert a is b
    assert a is not shared_server(exe,m,mm,alias='lease-test',port=19091,gpu_layers=99)
    assert a is not shared_server(exe,m,mm,alias='lease-test',port=19091,mmproj_offload=True)
    assert a is not shared_server(exe,m,mm,alias='lease-test',port=19091,parallel=2)
    first=LlamaCppVLM(a,'model-a',family='family-a'); second=LlamaCppVLM(b,'model-b',family='family-b')
    proc=Mock(); proc.poll.return_value=None; a.process=proc
    first.unload(); proc.terminate.assert_not_called(); assert a.status()['leases']==1
    second.unload(); proc.terminate.assert_called_once(); assert a.status()['leases']==0
    second.unload(); proc.terminate.assert_called_once()


def test_session_ui_lease_survives_reruns_is_idempotent_and_switches(tmp_path):
    from src.llama_cpp_backend import shared_server, _SERVER_POOL, ensure_session_server_lease, release_session_server_lease
    _SERVER_POOL.clear(); exe,m,mm=_files(tmp_path)
    first=shared_server(exe,m,mm,alias='ui-a',port=19092)
    second=shared_server(exe,m,mm,alias='ui-b',port=19093)
    p1=Mock(); p1.poll.return_value=None; first.process=p1
    session={}
    token,created=ensure_session_server_lease(session,first,'profile-a')
    assert created and first.status()['leases']==1
    again,created=ensure_session_server_lease(session,first,'profile-a')
    assert not created and again==token and first.status()['leases']==1
    # A Streamlit rerun reuses the string token in session state and does not reacquire.
    assert session['tavci_ui_server_lease']==token
    ensure_session_server_lease(session,second,'profile-b')
    p1.terminate.assert_called_once()
    assert second.status()['leases']==1 and session['tavci_ui_lease_profile']=='profile-b'
    release_session_server_lease(session); release_session_server_lease(session)
    assert second.status()['leases']==0

@pytest.mark.parametrize('new_selection',["gguf-smolvlm","gguf-qwen2.5-vl-7b","qwen2.5-vl-3b","smolvlm",None])
def test_session_profile_reconciliation_releases_lease_for_every_nonmatching_selection(tmp_path,new_selection):
    from src.llama_cpp_backend import shared_server, _SERVER_POOL, ensure_session_server_lease, reconcile_session_server_profile
    _SERVER_POOL.clear(); exe,m,mm=_files(tmp_path); server=shared_server(exe,m,mm,alias='switch',port=19094)
    proc=Mock(); proc.poll.return_value=None; server.process=proc
    session={}; ensure_session_server_lease(session,server,'gguf-qwen2.5-vl-3b')
    reconcile_session_server_profile(session,new_selection)
    assert server.status()['leases']==0
    assert not session.get('tavci_ui_server_lease')

def test_ui_profile_switch_preserves_active_inference_lease(tmp_path):
    from src.llama_cpp_backend import shared_server, _SERVER_POOL, ensure_session_server_lease, reconcile_session_server_profile
    _SERVER_POOL.clear(); exe,m,mm=_files(tmp_path); server=shared_server(exe,m,mm,alias='active-inference',port=19095)
    proc=Mock(); proc.poll.return_value=None; server.process=proc
    adapter=LlamaCppVLM(server,'model-a')
    session={}; ensure_session_server_lease(session,server,'gguf-qwen2.5-vl-3b')
    reconcile_session_server_profile(session,None)
    assert session.get('tavci_ui_server_lease') is None
    assert server.status()['leases']==1 and server.status()['running']
    proc.terminate.assert_not_called()
    adapter.unload()
    proc.terminate.assert_called_once()

def _healthy_response():
    class Response:
        status=200
        def __enter__(self): return self
        def __exit__(self,*args): pass
    return Response()

@pytest.mark.parametrize('failure',["missing_executable","invalid_header","popen","immediate_exit","timeout"])
def test_failed_start_releases_new_ui_lease_and_cleans_process(tmp_path,monkeypatch,failure):
    from src.llama_cpp_backend import start_session_server
    monkeypatch.chdir(tmp_path)
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm,alias='failed-'+failure,startup_timeout=.01,port=_free_port())
    if failure=='missing_executable': exe.unlink()
    if failure=='invalid_header': m.write_bytes(b'NOPE'+b'x'*1_000_000)
    if failure=='popen': monkeypatch.setattr('src.llama_cpp_backend.subprocess.Popen',Mock(side_effect=OSError('create process failed')))
    if failure=='immediate_exit':
        proc=Mock(); proc.poll.return_value=7; proc.returncode=7
        monkeypatch.setattr('src.llama_cpp_backend.subprocess.Popen',Mock(return_value=proc))
    if failure=='timeout':
        proc=Mock(); proc.poll.return_value=None
        monkeypatch.setattr('src.llama_cpp_backend.subprocess.Popen',Mock(return_value=proc))
        monkeypatch.setattr('src.llama_cpp_backend.urllib.request.urlopen',Mock(side_effect=OSError('not ready')))
        monkeypatch.setattr('src.llama_cpp_backend.time.sleep',lambda _:None)
    session={}
    with pytest.raises((FileNotFoundError,ValueError,OSError,RuntimeError,TimeoutError)):
        start_session_server(session,server,'gguf-failure')
    assert server.status()['leases']==0
    assert 'tavci_ui_server_lease' not in session
    assert not server.status()['running'] and server.process is None
    if failure in {'popen','immediate_exit','timeout'}:
        assert server.log_path.exists()

def test_failed_start_can_retry_successfully_without_stale_lease(tmp_path,monkeypatch):
    from src.llama_cpp_backend import start_session_server, release_session_server_lease
    monkeypatch.chdir(tmp_path)
    exe,m,mm=_files(tmp_path); server=LlamaCppServer(exe,m,mm,alias='retry',startup_timeout=1,port=_free_port())
    proc=Mock(); proc.poll.return_value=None
    popen=Mock(side_effect=[OSError('temporary failure'),proc])
    monkeypatch.setattr('src.llama_cpp_backend.subprocess.Popen',popen)
    monkeypatch.setattr('src.llama_cpp_backend.urllib.request.urlopen',lambda *a,**k:_healthy_response())
    session={}
    with pytest.raises(RuntimeError,match='temporary failure.*log:'):
        start_session_server(session,server,'gguf-retry')
    assert server.status()['leases']==0
    start_session_server(session,server,'gguf-retry')
    assert server.status()['leases']==1 and server.status()['running']
    release_session_server_lease(session)
    assert server.status()['leases']==0 and not server.status()['running']


def test_approved_qwen3b_ui_start_writes_identity_sidecar_and_separate_logs(tmp_path, monkeypatch):
    import psutil
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "gguf"; root.mkdir()
    exe = root / "llama-server.exe"; exe.write_bytes(b"mock server binary")
    model = root / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"; model.write_bytes(b"GGUF" + b"m" * 1_000_000)
    projector = root / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"; projector.write_bytes(b"GGUF" + b"p" * 1_000_000)
    port = 8091
    monkeypatch.setattr("src.llama_cpp_backend.socket.socket.connect_ex", lambda self, address: 1)
    monkeypatch.setattr("src.llama_cpp_backend.local_resource_snapshot", lambda: {
        "host_ram_available_gib": 8.0, "gpu_available": True,
        "gpu_vram_free_gib": 7.0, "gpu_vram_total_gib": 8.0})
    server = LlamaCppServer(exe, model, projector, port=port, alias="tavci-qwen2.5-vl-3b",
                            context_size=2048, gpu_layers=99, mmproj_offload=True, parallel=1)
    process = Mock(); process.pid = 98765; process.poll.return_value = None
    monkeypatch.setattr("src.llama_cpp_backend.subprocess.Popen", Mock(return_value=process))
    monkeypatch.setattr(psutil, "Process", lambda pid: type("Live", (), {"create_time": lambda self: 1700000000.0})())

    class Response:
        status = 200
        def __init__(self, body=b""): self.body = body
        def __enter__(self): return self
        def __exit__(self, *args): return None
        def read(self): return self.body

    def urlopen(url, timeout=1):
        if url.endswith("/health"):
            return Response(json.dumps({"status": "ok"}).encode())
        if url.endswith("/v1/models"):
            return Response(json.dumps({"data": [{"id": "tavci-qwen2.5-vl-3b"}]}).encode())
        raise AssertionError(f"unexpected non-inference URL: {url}")
    monkeypatch.setattr("src.llama_cpp_backend.urllib.request.urlopen", urlopen)

    server.start()
    assert server.stdout_log_path.is_file() and server.stderr_log_path.is_file()
    assert server.attestation_path.is_file()
    payload = json.loads(server.attestation_path.read_text(encoding="utf-8"))
    assert payload["server_pid"] == process.pid
    assert payload["host"] == "127.0.0.1" and payload["port"] == port
    assert payload["alias"] == "tavci-qwen2.5-vl-3b"
    assert payload["gpu_layers_requested"] == 99 and payload["mmproj_offload_requested"] is True
    assert payload["context_size"] == 2048 and payload["parallel"] == 1
    assert payload["schema_version"] == 3
    assert payload["diagnostic_logging"] == {"enabled": False, "verbosity": None, "arguments": []}
    assert payload["schema_version"] == 3
    assert payload["diagnostic_logging"] == {"enabled": False, "verbosity": None, "arguments": []}
    assert Path(payload["stdout_log"]) == server.stdout_log_path.resolve()
    assert Path(payload["stderr_log"]) == server.stderr_log_path.resolve()
    server.stop()

def test_concurrent_start_serializes_process_creation_and_readiness(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    exe,m,mm=_files(tmp_path)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    server=LlamaCppServer(exe,m,mm,alias='concurrent',startup_timeout=2,port=port)
    server.command=Mock(return_value=['mock-llama-server'])
    entered=threading.Event(); allow_health=threading.Event(); proc=Mock(); proc.poll.return_value=None
    popen=Mock(return_value=proc); monkeypatch.setattr('src.llama_cpp_backend.subprocess.Popen',popen)
    def health(*args,**kwargs):
        entered.set(); assert allow_health.wait(2); return _healthy_response()
    monkeypatch.setattr('src.llama_cpp_backend.urllib.request.urlopen',health)
    outcomes=[]
    def launch():
        try: server.start(); outcomes.append('started')
        except Exception as exc: outcomes.append(exc)
    first=threading.Thread(target=launch); second=threading.Thread(target=launch)
    first.start(); assert entered.wait(2), outcomes; second.start(); time.sleep(.05); allow_health.set()
    first.join(2); second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert popen.call_count==1 and outcomes.count('started')==1
    assert sum(isinstance(x,RuntimeError) for x in outcomes)==1
    assert server.process is proc and server.status()['running']
    server.stop()

def test_manifest_integrity_distinguishes_local_hash_from_trusted_digest(tmp_path):
    from scripts.download_local_gguf_models import inspect_gguf, reconcile_file_integrity, manifest_integrity
    path=tmp_path/'local.gguf'; path.write_bytes(b'GGUF'+b'x'*1_000_001)
    item=inspect_gguf(path)
    untrusted=reconcile_file_integrity(item,None)
    assert untrusted['downloaded'] and untrusted['gguf_header_validated'] and untrusted['local_sha256_recorded']
    assert not untrusted['remote_digest_available'] and not untrusted['trusted_digest_compared']
    assert untrusted['trusted_digest_matched'] is None and not untrusted['integrity_verified']
    state=manifest_integrity([untrusted])
    assert state['local_sha256_recorded'] and not state['integrity_verified']
    matched=reconcile_file_integrity(item,item['local_sha256'])
    assert matched['trusted_digest_compared'] and matched['trusted_digest_matched'] and matched['integrity_verified']


@pytest.mark.parametrize('key,model_id,family',[
    ('gguf-smolvlm','HuggingFaceTB/SmolVLM-Instruct','smolvlm'),
    ('gguf-qwen2.5-vl-3b','Qwen/Qwen2.5-VL-3B-Instruct','qwen2.5-vl'),
    ('gguf-qwen2.5-vl-7b','Qwen/Qwen2.5-VL-7B-Instruct','qwen2.5-vl')])
def test_registry_preserves_model_identity_alias_and_family(key,model_id,family,monkeypatch,tmp_path):
    from src.model_registry import CATALOG, make_vlm
    monkeypatch.setenv('EAIC_GGUF_DIR',str(tmp_path)); monkeypatch.setenv('EAIC_LLAMA_SERVER',str(tmp_path/'llama-server.exe'))
    adapter=make_vlm(CATALOG[key]); profile=GGUF_PROFILES[key[5:]]
    assert adapter.model_id==model_id and adapter.family==family
    assert adapter.server.alias==profile.alias


def test_transformers_and_gguf_family_ids_match():
    from src.model_registry import CATALOG
    assert CATALOG['smolvlm'].family==GGUF_PROFILES['smolvlm'].family=='smolvlm'
    assert CATALOG['qwen2.5-vl-3b'].family==GGUF_PROFILES['qwen2.5-vl-3b'].family
    assert CATALOG['qwen2.5-vl-7b'].family==CATALOG['qwen2.5-vl-3b'].family
