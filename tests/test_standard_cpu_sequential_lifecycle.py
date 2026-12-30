from __future__ import annotations

import datetime as dt
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest


def _safe_snapshot(**updates):
    result = {
        "host_ram_total_gib": 16.0, "host_ram_available_gib": 1.25,
        "system_commit_limit_gib": 16.0, "system_commit_available_gib": 8.0,
        "system_commit_used_percent": 50.0, "windows_memory_load_percent": 60.0,
        "captured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    result.update(updates)
    return result


class _Process:
    pid = 4012
    def __init__(self): self.returncode = None
    def poll(self): return self.returncode
    def terminate(self): self.returncode = 0
    def wait(self, timeout=None): return self.returncode


class _Generator:
    local = True
    model_id = "Qwen/Qwen2.5-VL-3B-Instruct"
    def __init__(self, server): self.server = server; self.unloaded = False
    def unload(self):
        self.unloaded = True
        self.server._leases -= 1


class _Server:
    port = 8094
    alias = "tavci-qwen2.5-vl-3b-cpu"
    def __init__(self):
        self.process = _Process()
        self.process_identity = {"pid": self.process.pid, "process_create_time_epoch": 1234.5}
        self.executable = Path("llama-server.exe").resolve()
        self._leases = 2
        self._lock = threading.RLock()
        self.stopped = False
    def _cpu_commandline_valid(self, cmdline): return True
    def cpu_endpoint_readiness(self, listener): return {"ready": True, "alias": self.alias}
    def stop(self):
        self.process.terminate()
        self.stopped = True
        self.process = None
        self.process_identity = None


def _toolbox(server):
    from src.toolbox import Toolbox
    return Toolbox(generator=_Generator(server), verifier=SimpleNamespace(model_id="verifier"))


def test_qwen_sequential_release_requires_exact_owner_and_confirms_process_listener_release(monkeypatch):
    import src.llama_cpp_backend as backend
    import src.standard_cpu_lifecycle as lifecycle
    import src.standard_cpu_policy as policy

    server = _Server()
    toolbox = _toolbox(server)
    session = {"tavci_ui_server_lease": "session-token", "tavci_ui_lease_profile": "gguf-qwen2.5-vl-3b-cpu"}
    monkeypatch.setattr(backend, "session_owns_server_lease", lambda *args: True)
    def release_ui(session_arg):
        session_arg.pop("tavci_ui_server_lease")
        session_arg.pop("tavci_ui_lease_profile")
        server._leases -= 1
        server.stop()
        return True
    monkeypatch.setattr(backend, "release_session_server_lease", release_ui)
    def listener(port):
        if server.stopped:
            return {"port": port, "listening": False}
        return {"port": port, "listening": True, "pid": 4012,
                "process_create_time_epoch": 1234.5, "executable_path": str(server.executable),
                "cmdline": ["llama-server.exe", "--host", "127.0.0.1", "--port", "8094"]}
    monkeypatch.setattr(backend, "_listener_process_info", listener)
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda pid=None: _safe_snapshot())

    outcome = lifecycle.release_owned_qwen_for_verifier(
        toolbox, session, server, "gguf-qwen2.5-vl-3b-cpu")
    assert outcome["ready"] is True
    assert outcome["process_exit_confirmed"] is True
    assert outcome["listener_release_confirmed"] is True
    assert outcome["server_pid"] == 4012
    assert toolbox.generator.unloaded is True
    assert server.stopped is True
    assert server._leases == 0
    assert session == {}


def test_qwen_sequential_release_refuses_other_leases_without_stopping_server(monkeypatch):
    import src.llama_cpp_backend as backend
    import src.standard_cpu_lifecycle as lifecycle

    server = _Server()
    server._leases = 3
    toolbox = _toolbox(server)
    monkeypatch.setattr(backend, "session_owns_server_lease", lambda *args: True)
    monkeypatch.setattr(backend, "_listener_process_info", lambda port: {
        "listening": True, "pid": 4012, "process_create_time_epoch": 1234.5,
        "executable_path": str(server.executable),
        "cmdline": ["llama-server.exe", "--host", "127.0.0.1", "--port", "8094"]})
    with pytest.raises(RuntimeError, match="exactly the current UI and generator leases"):
        lifecycle.release_owned_qwen_for_verifier(
            toolbox, {"tavci_ui_server_lease": "token"}, server, "gguf-qwen2.5-vl-3b-cpu")
    assert toolbox.generator.unloaded is False
    assert server.stopped is False
    assert server._leases == 3


def test_local_cpu_generator_release_is_not_blocked_by_low_ram(monkeypatch):
    import src.llama_cpp_backend as backend
    import src.standard_cpu_lifecycle as lifecycle
    from src.toolbox import Toolbox

    class LocalModel:
        local = True
        model_id = "local/generator"
        unloaded = False
        def unload(self): self.unloaded = True

    generator = LocalModel()
    tb = Toolbox(generator=generator, verifier=SimpleNamespace(model_id="verifier"))
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot", lambda pid=None: _safe_snapshot())
    outcome = lifecycle.release_local_generator_for_verifier(tb)
    assert outcome["ready"] is True
    assert outcome["model_release_confirmed"] is True
    assert generator.unloaded is True


def test_toolbox_guard_allows_low_ram_but_blocks_fresh_critical_os_pressure(monkeypatch):
    import src.llama_cpp_backend as backend
    from src.toolbox import Toolbox

    class LocalModel:
        local = True
        model_id = "local/cpu-model"
        def unload(self): pass

    model = LocalModel()
    tb = Toolbox(generator=model, standard_cpu_mode=True)
    calls = []
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot",
                        lambda pid=None: _safe_snapshot(host_ram_available_gib=0.2))
    assert tb.guard(model, lambda: calls.append("low-ram-call") or "ok") == "ok"
    assert calls == ["low-ram-call"]
    monkeypatch.setattr(backend, "local_cpu_resource_snapshot",
                        lambda pid=None: _safe_snapshot(windows_memory_load_percent=95.0))
    with pytest.raises(RuntimeError, match="critical OS pressure"):
        tb.guard(model, lambda: calls.append("must-not-run"))
    assert calls == ["low-ram-call"]
