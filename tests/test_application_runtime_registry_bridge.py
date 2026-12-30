from dataclasses import replace
from pathlib import Path

from src import model_registry as registry
from src.model_registry import RegistryConfig


def test_application_mode_uses_only_8093_and_never_queries_unowned_listener(tmp_path, monkeypatch):
    model_root = tmp_path / "gguf"
    model_root.mkdir()
    profile = registry.GGUF_PROFILES["qwen2.5-vl-3b"]
    model = model_root / profile.model_file
    projector = model_root / profile.mmproj_file
    executable = tmp_path / "llama-server.exe"
    model.write_bytes(b"GGUF" + b"x" * 32)
    projector.write_bytes(b"GGUF" + b"x" * 32)
    executable.write_bytes(b"test executable identity placeholder")
    monkeypatch.setenv("EAIC_GGUF_DIR", str(model_root))

    listener_calls = []
    def listener(port):
        listener_calls.append(port)
        assert port == 8093
        return {"host": "127.0.0.1", "port": port, "listening": True,
                "inspection_status": "available", "pid": 444}
    monkeypatch.setattr(registry, "_listener_process_info", listener)
    monkeypatch.setattr(registry, "_gguf_asset_readiness", lambda path: {"ready": True, "status": "Verified", "reason": "test"})

    class FakeServer:
        process = None
        port = 8093
        def status(self):
            return {"running": False, "process_identity": None, "pid": None}
    monkeypatch.setattr(registry, "shared_server", lambda *args, **kwargs: FakeServer())

    cfg = RegistryConfig(mode="local")
    base = cfg.spec("gguf-qwen2.5-vl-3b")
    cfg.models[base.key] = replace(base, options={**base.options, "gguf_dir": str(model_root),
        "application_analysis_mode": "engineering_preview", "port": 8093,
        "llama_server_executable": str(executable)})
    row = registry._registry_model_status_details(base.key, cfg=cfg,
        resource_snapshot={"gpu_available": True, "host_ram_available_gib": 5.0, "gpu_vram_free_gib": 4.0})
    assert listener_calls == [8093]
    assert row["server_runtime_ready"] is False
    assert "current application runtime bridge v1 evidence is missing" in row["server_runtime_reason"]
    assert row["compatible"] is False


def test_make_vlm_honors_application_executable_and_port(monkeypatch):
    captured = {}
    class FakeAdapter:
        def __init__(self, server, *_args, **_kwargs):
            self.server = server
    class FakeServer:
        pass
    def fake_shared(executable, model, projector, **options):
        captured.update(executable=str(executable), options=options)
        return FakeServer()
    monkeypatch.setattr(registry, "shared_server", fake_shared)
    monkeypatch.setattr(registry, "LlamaCppVLM", FakeAdapter)
    spec = registry.CATALOG["gguf-qwen2.5-vl-3b"]
    spec = replace(spec, options={**spec.options,
        "llama_server_executable": r"C:\pinned\candidate\llama-server.exe",
        "port": 8093, "attach_existing_server": True})
    adapter = registry.make_vlm(spec)
    assert isinstance(adapter, FakeAdapter)
    assert captured["executable"] == r"C:\pinned\candidate\llama-server.exe"
    assert captured["options"]["port"] == 8093
