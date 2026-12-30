import json

import pytest

from src.model_registry import (CATALOG, MODES, ModelSpec, RegistryConfig, build_toolbox, config_from_env, default_roles, make_vlm,
                                requirements_for)
from src.vision_models import AnthropicVLM, HFLocalVLM, OpenAICompatibleVLM


def test_catalogue_is_honest_about_verification():
    for s in CATALOG.values():
        if s.verified:
            assert s.verified_on and s.source.startswith("https://"), s.key        # a verified entry names its source and date
        else:
            assert "unverified" in s.licence, s.key                                 # an unchecked entry says so
    assert MODES == ("baseline", "local")
    assert not any(spec.remote for spec in CATALOG.values())
    assert "not stated" in CATALOG["qwen2.5-vl-3b"].licence


def test_build_is_lazy_and_baseline_needs_no_remote():
    tb, rep = build_toolbox(RegistryConfig(mode="baseline"))
    assert tb is not None and tb.generator.model_id.startswith("Salesforce/blip") and tb.verifier is None
    assert any("no independent verifier" in n for n in tb.notes)
    assert not any(r.remote for r in rep.roles)


def test_legacy_frontier_environment_is_ignored_and_local_mode_restored():
    cfg = config_from_env({"EAIC_MODE": "frontier", "EAIC_FRONTIER_PROVIDER": "gemini",
                           "EAIC_FRONTIER_MODEL": "gemini-3.5-flash-lite"})
    assert cfg.mode == "local"
    assert "frontier" not in cfg.roles and "frontier" not in cfg.models


def test_remote_model_config_is_rejected_without_requesting_credentials():
    remote_spec = ModelSpec("remote", "gemini", "gemini-3.5-flash-lite")
    cfg = RegistryConfig(mode="local", roles={"generator": "remote"}, models={"remote": remote_spec})
    tb, rep = build_toolbox(cfg)
    gen = next(r for r in rep.roles if r.role == "generator")
    assert tb is None and gen.ready is False and "hosted inference is disabled" in gen.reason
    assert "API key" not in json.dumps(rep.to_dict())
    assert any("hosted inference is disabled" in r for r in requirements_for("local", cfg))


def test_local_openai_compatible_server_is_not_remote():
    spec = ModelSpec("local-api", "openai_compat", "m", options={"base_url": "http://localhost:8000/v1"})
    assert spec.remote is False
    assert make_vlm(spec).remote is False


def test_local_model_override_and_quant():
    cfg = config_from_env({"EAIC_MODE": "local", "EAIC_LOCAL_MODEL": "qwen2.5-vl-7b", "EAIC_LOCAL_QUANT": "4bit"})
    assert default_roles("local", cfg)["generator"] == "qwen2.5-vl-7b"
    m = make_vlm(cfg.spec("qwen2.5-vl-7b"))
    assert isinstance(m, HFLocalVLM) and m.quantization == "4bit" and m.family == "qwen2.5-vl"
    cfg2 = config_from_env({"EAIC_MODE": "local", "EAIC_LOCAL_MODEL": "org/some-new-vlm"})
    assert cfg2.spec("local").model_id == "org/some-new-vlm"


def test_json_config_roles_and_budgets(tmp_path, monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda model, policy, **kwargs: {"can_load": True, "reason": "mock hardware"})
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"mode": "local", "max_calls": 7, "roles": {"verifier": "llava-1.5-7b", "generator": "qwen2.5-vl-3b"},
                             "models": {"x": {"kind": "openai_compat", "model_id": "m", "options": {"base_url": "http://127.0.0.1:1/v1"}}}}))
    cfg = config_from_env({}, str(p))
    tb, rep = build_toolbox(cfg)
    assert tb.usage.max_calls == 7 and tb.verifier.family == "llava" and tb.generator.family == "qwen2.5-vl"
    assert tb.independent_verifier() is tb.verifier                   # different families


def test_phase20_qwen_inspection_config_is_explicit_local_and_same_family():
    from pathlib import Path
    project = Path(__file__).resolve().parents[1]
    config_path = project / "configs" / "models.phase20-qwen-inspection.example.json"
    cfg = config_from_env({}, str(config_path))
    roles = default_roles("local", cfg)
    assert roles["generator"] == roles["verifier"] == "gguf-qwen2.5-vl-3b"
    spec = cfg.spec(roles["verifier"])
    assert spec.kind == "llama_cpp" and spec.family == "qwen2.5-vl"
    assert spec.options["attach_existing_server"] is True
    assert spec.options["port"] == 8091 and spec.options["gpu_layers"] == 99
    assert spec.options["mmproj_offload"] is True and spec.options["parallel"] == 1
    assert "not independent verification" in json.loads(config_path.read_text(encoding="utf-8"))["_comment"]


def test_same_family_verifier_is_flagged(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda model, policy, **kwargs: {"can_load": True, "reason": "mock hardware"})
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b", "verifier": "qwen2.5-vl-7b"})
    tb, _ = build_toolbox(cfg)
    assert tb.independent_verifier() is None and any("same model family" in n for n in tb.notes)


@pytest.mark.parametrize("resource,reported,expected_status", [
    ("available_cpu_ram_gb", 3.99, "insufficient_host_ram"),
    ("current_free_vram_gb", 1.99, "insufficient_vram"),
])
def test_explicit_verifier_load_refuses_below_ram_and_vram_floors(monkeypatch, resource, reported, expected_status):
    import src.model_registry as registry

    def fake_make(spec, *args, **kwargs):
        model = HFLocalVLM(spec.model_id, family=spec.family, device="cuda")
        model.registry_key = spec.key
        model.checkpoint_identity = registry.checkpoint_record(spec)
        return model

    monkeypatch.setattr(registry, "make_vlm", fake_make)
    monkeypatch.setattr(HFLocalVLM, "available", lambda self: (True, ""))
    monkeypatch.setattr(registry, "_check_local_hf_adapter_path", lambda model: (True, "mock adapter"))
    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *args, **kwargs:
                        (True, "installed locally", "C:/mock/snapshot"))

    def preflight(model, *args, **kwargs):
        values = {"can_load": True, "available_cpu_ram_gb": 8.0,
                  "current_free_vram_gb": 8.0, "selected_device": "cuda", "reason": "mock"}
        if model.registry_key == "smolvlm":
            values[resource] = reported
        return values

    monkeypatch.setattr(registry, "model_hardware_preflight", preflight)
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id="smolvlm")
    toolbox, report = build_toolbox(cfg)
    assert toolbox is None
    verifier_row = next(row for row in report.roles if row.role == "verifier")
    assert verifier_row.status == expected_status


def test_hardware_preflight_refuses_when_ram_reserve_cannot_be_kept(monkeypatch):
    import src.model_registry as registry
    from src.gpu_memory import MemoryBackend, MemoryPolicy, GB

    class Backend(MemoryBackend):
        def has_cuda(self): return True
        def total(self): return 8 * GB
        def free(self): return 7 * GB

    monkeypatch.setattr(registry, "default_backend", lambda: Backend())
    monkeypatch.setattr(registry, "process_ram_bytes", lambda: (0, int(1.0 * GB)))
    monkeypatch.setattr(registry, "system_ram_bytes", lambda: (16 * GB, int(1.0 * GB)))
    model = make_vlm(CATALOG["qwen2.5-vl-3b"], default_quantization="4bit")
    status = registry.model_hardware_preflight(model, MemoryPolicy(vram_reserve_gb=1.0, ram_reserve_gb=3.0))
    assert status["can_load"] is False
    assert "RAM reserve" in status["reason"]
    assert status["status"] == "insufficient_host_ram"


def test_explicit_cuda_verification_does_not_fall_back_to_cpu(monkeypatch):
    import src.model_registry as registry
    from src.gpu_memory import MemoryBackend, MemoryPolicy, GB

    class NoCudaBackend(MemoryBackend):
        def has_cuda(self): return False
        def total(self): return 0
        def free(self): return 0

    monkeypatch.setattr(registry, "default_backend", lambda: NoCudaBackend())
    monkeypatch.setattr(registry, "process_ram_bytes", lambda: (int(0.5 * GB), int(12 * GB)))
    monkeypatch.setattr(registry, "system_ram_bytes", lambda: (int(16 * GB), int(12 * GB)))
    model = HFLocalVLM(CATALOG["smolvlm"].model_id, family="smolvlm", device="cuda")
    status = registry.model_hardware_preflight(model, MemoryPolicy(ram_reserve_gb=3.0),
                                               include_alternatives=False)
    assert status["can_load"] is False
    assert status["status"] == "cuda_unavailable"
    assert status["selected_device"] == "cuda"
    assert "CPU fallback is disabled" in status["reason"]


@pytest.mark.parametrize("load_gb,operation_gb,expected_gb", [
    (0.365, 1.220, 4.220), (0.869, 1.724, 4.724), (1.523, 2.378, 5.378),
])
def test_top_level_preflight_summary_uses_complete_operation_memory(load_gb, operation_gb, expected_gb):
    from src.model_registry import aggregate_preflight_hardware
    summary = aggregate_preflight_hardware([{
        "estimated_load_peak_ram_gb": load_gb,
        "estimated_complete_operation_system_ram_delta_gb": operation_gb,
        "available_cpu_ram_gb": 3.5,
        "total_system_ram_gb": 16.0,
    }], 3.0)
    assert summary["estimated_peak_model_load_working_set_gb"] == pytest.approx(load_gb)
    assert summary["estimated_peak_complete_operation_ram_delta_gb"] == pytest.approx(operation_gb)
    assert summary["estimated_peak_host_requirement_including_reserve_gb"] == pytest.approx(expected_gb)


def test_top_level_preflight_summary_uses_maximum_of_sequential_roles():
    from src.model_registry import aggregate_preflight_hardware
    summary = aggregate_preflight_hardware([
        {"estimated_load_peak_ram_gb": 0.365, "estimated_complete_operation_system_ram_delta_gb": 1.220},
        {"estimated_load_peak_ram_gb": 0.869, "estimated_complete_operation_system_ram_delta_gb": 1.724},
        {"estimated_load_peak_ram_gb": 1.523, "estimated_complete_operation_system_ram_delta_gb": 2.378},
    ], 3.0)
    assert summary["models_loaded_simultaneously"] is False
    assert summary["estimated_peak_model_load_working_set_gb"] == pytest.approx(1.523)
    assert summary["estimated_peak_host_requirement_including_reserve_gb"] == pytest.approx(5.378)


def test_smol_preflight_gates_on_measured_pipeline_vram_peak(monkeypatch):
    import src.model_registry as registry
    from src.gpu_memory import MemoryBackend, MemoryPolicy, GB

    class Backend(MemoryBackend):
        def has_cuda(self): return True
        def total(self): return 8 * GB
        def free(self): return 4.5 * GB

    monkeypatch.setattr(registry, "default_backend", lambda: Backend())
    monkeypatch.setattr(registry, "process_ram_bytes", lambda: (int(0.5 * GB), int(8 * GB)))
    monkeypatch.setattr(registry, "system_ram_bytes", lambda: (int(16 * GB), int(8 * GB)))
    model = make_vlm(CATALOG["smolvlm"])
    status = registry.model_hardware_preflight(model, MemoryPolicy(vram_reserve_gb=1.0, ram_reserve_gb=3.0),
                                               include_alternatives=False)
    assert status["estimated_model_footprint_vram_gb"] == pytest.approx(2.15)
    assert status["estimated_inference_peak_vram_gb"] == pytest.approx(4.812)
    assert status["status"] == "insufficient_vram"
    assert "complete inference peak" in status["reason"]


def test_rejected_selected_generator_is_not_reported_as_unconfigured(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda model, policy, **kwargs: {
        "can_load": False, "status": "insufficient_host_ram", "reason": "needs RAM reserve", "alternatives": []})
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-7b"})
    tb, rep = build_toolbox(cfg)
    assert tb is None
    assert any("configured but unavailable" in m and "insufficient_host_ram" in m for m in rep.messages)
    assert not any("no generator model is configured" in m for m in rep.messages)


def test_unknown_mode_and_model():
    with pytest.raises(ValueError):
        default_roles("turbo", RegistryConfig())
    tb, rep = build_toolbox(RegistryConfig(mode="local", roles={"generator": "nope"}))
    assert tb is None and any("unknown model" in r.reason for r in rep.roles)


def test_revision_from_model_config_reaches_local_vlm_spec():
    from src.model_registry import _spec_from_dict
    spec = _spec_from_dict("pinned", {"kind": "hf_local", "model_id": "org/model", "revision": "abc123"})
    model = make_vlm(spec)
    assert spec.revision == "abc123"
    assert model.revision == "abc123"


def test_supported_local_vlm_catalog_revisions_are_immutable():
    from src.model_registry import CATALOG
    expected = {
        "smolvlm": "bb436dc36521da6d8cf80a8fdeb12e6b2e323f81",
        "qwen2.5-vl-3b": "66285546d2b821cf421d4f5eb2576359d3770cd3",
        "qwen2.5-vl-7b": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
    }
    assert {key: CATALOG[key].revision for key in expected} == expected
    assert all(len(revision) == 40 for revision in expected.values())


def test_supported_model_construction_is_local_files_only_and_verifier_keys_are_registry_owned():
    from src.model_registry import verification_model_keys
    for key in ("qwen2.5-vl-3b", "qwen2.5-vl-7b", "llava-1.5-7b", "smolvlm"):
        model = make_vlm(CATALOG[key])
        assert model.local_files_only is True
    assert set(verification_model_keys()) >= {"qwen2.5-vl-3b", "qwen2.5-vl-7b", "llava-1.5-7b", "smolvlm"}


def test_local_hub_snapshot_revision_is_recorded_only_from_canonical_commit_path(tmp_path):
    import src.model_registry as registry
    commit = "a" * 40
    snapshot = tmp_path / "models--org--model" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    assert registry._resolved_snapshot_revision(str(snapshot)) == commit
    assert registry._resolved_snapshot_revision(str(tmp_path / "mock" / "snapshot")) is None


def test_hf_snapshot_preflight_always_uses_offline_cache_lookup(tmp_path, monkeypatch):
    import huggingface_hub
    import src.model_registry as registry
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")
    observed = {}

    def fake_snapshot_download(**kwargs):
        observed.update(kwargs)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    installed, state, location = registry._cached_hf_snapshot(CATALOG["smolvlm"])
    assert installed and state == "installed locally" and location == str(snapshot)
    assert observed["local_files_only"] is True


def test_hf_cache_resolution_accepts_runtime_files_when_optional_repo_metadata_is_missing(tmp_path, monkeypatch):
    import huggingface_hub
    import src.model_registry as registry

    spec = CATALOG["qwen2.5-vl-3b"]
    snapshot = (tmp_path / ("models--" + spec.model_id.replace("/", "--")) /
                "snapshots" / spec.revision)
    snapshot.mkdir(parents=True)
    for name in ("config.json", "model.safetensors.index.json", "model-00001-of-00001.safetensors",
                 "preprocessor_config.json", "tokenizer.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")

    def optional_metadata_missing(**kwargs):
        assert kwargs["local_files_only"] is True
        raise OSError("cached snapshot is missing optional .gitattributes and LICENSE metadata")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", optional_metadata_missing)
    installed, state, location = registry._cached_hf_snapshot(spec, cache_dir=str(tmp_path))
    assert installed is True
    assert state == "installed locally"
    assert str(snapshot) in location
    assert "optional repository metadata" in location


def test_hf_cache_resolution_does_not_substitute_a_different_cached_revision(tmp_path, monkeypatch):
    import huggingface_hub
    import src.model_registry as registry

    spec = CATALOG["qwen2.5-vl-3b"]
    other = "a" * 40
    snapshot = (tmp_path / ("models--" + spec.model_id.replace("/", "--")) /
                "snapshots" / other)
    snapshot.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json"):
        (snapshot / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "snapshot_download",
                        lambda **kwargs: (_ for _ in ()).throw(OSError("pinned revision absent")))
    installed, state, _ = registry._cached_hf_snapshot(spec, cache_dir=str(tmp_path))
    assert installed is False
    assert state == "not installed locally"


@pytest.mark.parametrize("resource,status", [
    ({"status": "insufficient_host_ram", "available_cpu_ram_gb": 4.1,
      "current_free_vram_gb": 6.0}, "Insufficient RAM"),
    ({"status": "insufficient_vram", "available_cpu_ram_gb": 8.0,
      "current_free_vram_gb": 1.5}, "Insufficient VRAM"),
])
def test_readiness_keeps_installation_distinct_from_resource_blockers(monkeypatch, resource, status):
    import src.model_registry as registry

    monkeypatch.setattr(registry, "_package_available", lambda module: True)
    cfg = RegistryConfig(mode="local", default_quantization=None)
    result = {
        "registry_key": "smolvlm", "installed": True, "compatible": False,
        "installation_status": "installed locally", "local_snapshot": "C:/cache/smolvlm",
        "supported_backend": "Transformers local", "supported_for_verification": True,
        "adapter_compatibility": "AutoModelForImageTextToText maps local config model_type=idefics3",
        "resource_requirements": resource, "reason": "resource gate refused model load",
    }
    status_row = registry._enrich_model_readiness("smolvlm", cfg, result)
    assert status_row["local_installation_status"] == "Installed"
    assert status_row["hardware_readiness"] == status
    assert status_row["availability"] == "Unavailable"
    assert status_row["selectable_for_verification"] is False


def test_adapter_status_does_not_claim_qwen3_is_a_verifier(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "_registry_model_status_details", lambda *args, **kwargs: {
        "registry_key": "qwen3-vl-8b", "installed": False,
        "installation_status": "not installed locally", "compatible": False,
        "supported_backend": "Transformers local", "supported_for_verification": False,
        "resource_requirements": {}, "reason": "local cache miss"})
    row = registry.registry_model_status("qwen3-vl-8b", cfg=RegistryConfig(mode="local"))
    assert row["local_installation_status"] == "Missing"
    assert row["verification_adapter_status"] == "Adapter unavailable"
    assert row["readiness_status"] == "Adapter unavailable"
    assert row["availability"] == "Unavailable"


def _ready_gguf_registry_fixture(monkeypatch, tmp_path, runtime=None, snapshot=None, *, executable=True):
    import src.model_registry as registry

    root = tmp_path / "gguf"
    root.mkdir()
    model = root / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector = root / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    model.write_bytes(b"GGUF" + b"m" * 32)
    projector.write_bytes(b"GGUF" + b"p" * 32)
    exe = tmp_path / "llama-server.exe"
    if executable:
        exe.write_bytes(b"mock llama server")
    monkeypatch.setenv("EAIC_GGUF_DIR", str(root))
    monkeypatch.setenv("EAIC_LLAMA_SERVER", str(exe))
    monkeypatch.setattr(registry, "local_resource_snapshot", lambda: snapshot or {
        "host_ram_available_gib": 6.0, "gpu_available": True, "gpu_vram_free_gib": 6.0,
        "gpu_vram_total_gib": 8.0})
    monkeypatch.setattr(registry, "_gguf_asset_readiness", lambda path: {
        "ready": True, "status": "Verified", "reason": "mock trusted digest match", "path": str(path)})
    monkeypatch.setattr(registry, "_inspect_qwen3b_runtime", lambda *args, **kwargs: runtime or {
        "ready": True, "status": "Ready", "reason": "mock strict runner attestation passed",
        "endpoint_healthy": True, "attestation_path": "mock.runtime.json"})
    monkeypatch.setattr(registry, "_listener_process_info", lambda port: {
        "pid": 24680, "listening": True, "host": "127.0.0.1", "port": port,
        "executable_path": str(exe), "process_create_time_epoch": 1700000000.0,
        "cmdline": [str(exe), "--host", "127.0.0.1"]})
    monkeypatch.setattr(registry, "shared_server", lambda *args, **kwargs: type("Server", (), {
        "status": lambda self: {"running": False, "model_bytes": model.stat().st_size,
                                 "mmproj_bytes": projector.stat().st_size}})())
    return registry, root, model, projector, exe


def test_gguf_ready_requires_all_resource_and_runtime_gates_and_fit_profile_is_informational(monkeypatch, tmp_path):
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path)
    cfg = RegistryConfig(mode="local", roles={"local": "gguf-qwen2.5-vl-3b"})
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=cfg)
    assert row["runnable_for_generation"] is True
    assert row["server_runtime_status"] == "Ready"
    assert row["readiness_status"] == "Ready"
    assert row["resource_requirements"]["minimum_available_ram_gib"] == 3.0
    assert row["resource_requirements"]["required_free_vram_gib"] == 2.0
    # There is no fit-profile field or measured-profile requirement in the gate.
    assert "fit_profile" not in row and "measured_fit_profile" not in row


def test_gguf_readiness_uses_the_ui_resource_snapshot_when_supplied(monkeypatch, tmp_path):
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path)
    displayed_snapshot = {"host_ram_available_gib": 4.25, "gpu_available": True,
                          "gpu_vram_free_gib": 3.5, "gpu_vram_total_gib": 8.0}
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=RegistryConfig(mode="local"),
                                         resource_snapshot=displayed_snapshot)
    assert row["resource_requirements"]["current_snapshot"] == displayed_snapshot


@pytest.mark.parametrize("bad_asset", ["model", "projector"])
def test_gguf_model_or_projector_identity_mismatch_blocks_generation(monkeypatch, tmp_path, bad_asset):
    registry, _, model, projector, _ = _ready_gguf_registry_fixture(monkeypatch, tmp_path)
    mismatched_path = model if bad_asset == "model" else projector

    def asset_status(path):
        if path == mismatched_path:
            return {"ready": False, "status": "Invalid model/projector",
                    "reason": "SHA-256 differs from trusted manifest"}
        return {"ready": True, "status": "Verified", "reason": "trusted digest match"}

    monkeypatch.setattr(registry, "_gguf_asset_readiness", asset_status)
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=RegistryConfig(mode="local"))
    assert row["runnable_for_generation"] is False
    assert row["compatible"] is False
    assert f"{bad_asset} identity" in row["readiness_reason"]


@pytest.mark.parametrize("runtime_status", [
    "Server unavailable", "Server identity mismatch", "Attestation missing or invalid",
    "Invalid model/projector", "CUDA attestation incomplete", "Unknown",
])
def test_gguf_runtime_failures_are_fail_closed(monkeypatch, tmp_path, runtime_status):
    runtime = {"ready": False, "status": runtime_status, "reason": f"mock {runtime_status} blocker"}
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path, runtime=runtime)
    cfg = RegistryConfig(mode="local", roles={"local": "gguf-qwen2.5-vl-3b"})
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=cfg)
    assert row["runnable_for_generation"] is False
    assert row["compatible"] is False
    assert runtime_status in row["readiness_reason"]


@pytest.mark.parametrize("resource,value,expected", [
    ("host_ram_available_gib", 2.99, "Insufficient RAM"),
    ("gpu_vram_free_gib", 1.99, "Insufficient VRAM"),
])
def test_gguf_readiness_preserves_ram_and_vram_floors(monkeypatch, tmp_path, resource, value, expected):
    snapshot = {"host_ram_available_gib": 6.0, "gpu_available": True,
                "gpu_vram_free_gib": 6.0, "gpu_vram_total_gib": 8.0}
    snapshot[resource] = value
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path, snapshot=snapshot)
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=RegistryConfig(mode="local"))
    assert row["runnable_for_generation"] is False
    assert row["hardware_readiness"] == expected


@pytest.mark.parametrize(("available_ram", "expected_ready"), [
    (2.99, False), (3.00, True), (3.27, True), (3.50, True), (3.77, True), (3.84, True),
])
def test_standard_qwen3b_analyse_ram_floor_boundary(monkeypatch, tmp_path, available_ram, expected_ready):
    snapshot = {"host_ram_available_gib": available_ram, "gpu_available": True,
                "gpu_vram_free_gib": 6.0, "gpu_vram_total_gib": 8.0}
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path, snapshot=snapshot)
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b",
        cfg=RegistryConfig(mode="local", roles={"local": "gguf-qwen2.5-vl-3b"}))
    assert row["resource_requirements"]["minimum_available_ram_gib"] == 3.0
    assert row["runnable_for_generation"] is expected_ready
    assert row["hardware_readiness"] == ("Ready" if expected_ready else "Insufficient RAM")


def test_other_gguf_model_keeps_existing_ram_floor(monkeypatch, tmp_path):
    from src.local_analyse_resource_policy import minimum_ram_for_model
    assert minimum_ram_for_model("gguf-qwen2.5-vl-7b") == 4.0
    assert minimum_ram_for_model("gguf-qwen2.5-vl-3b", application_analysis_mode="engineering_preview") == 4.0
    assert minimum_ram_for_model("gguf-qwen2.5-vl-3b", application_analysis_mode="official_research") == 4.0


def test_gguf_missing_executable_is_reported_as_missing_dependency(monkeypatch, tmp_path):
    registry, *_ = _ready_gguf_registry_fixture(monkeypatch, tmp_path, executable=False)
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=RegistryConfig(mode="local"))
    assert row["runnable_for_generation"] is False
    assert row["hardware_readiness"] == "Missing dependency"
    assert "llama-server.exe" in row["missing_runtime_packages"]


def test_gguf_manifest_digest_mismatch_is_invalid_model_identity(tmp_path):
    import hashlib
    import src.model_registry as registry

    root = tmp_path / "gguf"; root.mkdir()
    model = root / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    model.write_bytes(b"GGUF" + b"x" * 128)
    expected = hashlib.sha256(model.read_bytes()).hexdigest()
    (root / "manifest.json").write_text(json.dumps({"models": {"qwen2.5-vl-3b": {"local_files": [{
        "filename": model.name, "local_sha256": expected, "integrity_verified": True,
        "trusted_digest_matched": True}]}}}), encoding="utf-8")
    registry._cached_file_sha256.cache_clear()
    assert registry._gguf_asset_readiness(model)["ready"] is True
    model.write_bytes(b"GGUF" + b"y" * 128)
    registry._cached_file_sha256.cache_clear()
    result = registry._gguf_asset_readiness(model)
    assert result["ready"] is False
    assert result["status"] == "Invalid model/projector"
    assert "SHA-256 differs" in result["reason"]


def test_general_optional_providers_stay_local_only():
    from src.model_registry import make_grounder
    from src.reliability_analyzer import ClipScorer
    from src.model_registry import CATALOG
    grounder = make_grounder(CATALOG["owlv2"])
    clip = ClipScorer(CATALOG["clip-b32"].model_id, local_files_only=True)
    assert grounder.local_files_only is True
    assert clip.local_files_only is True


def test_verification_inventory_includes_image_capable_gguf_candidates(monkeypatch):
    import src.model_registry as registry

    def status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "supports_image_input": spec.supports_image_input,
                "supported_backend": spec.kind, "selectable_for_verification": False,
                "verification_adapter_status": "Adapter unavailable",
                "readiness_reason": "No implemented GGUF cross-model verifier adapter."}

    monkeypatch.setattr(registry, "registry_model_status", status)
    rows = registry.verification_registry_rows(cfg=RegistryConfig(mode="local"),
                                               generator_key="gguf-qwen2.5-vl-3b")
    by_key = {row["registry_key"]: row for row in rows}
    assert {"gguf-smolvlm", "gguf-qwen2.5-vl-3b", "gguf-qwen2.5-vl-7b"} <= set(by_key)
    assert all(by_key[key]["selectable_for_verification"] is False
               for key in ("gguf-smolvlm", "gguf-qwen2.5-vl-3b", "gguf-qwen2.5-vl-7b"))


def test_standard_cpu_blocks_gpu_gguf_but_exposes_versioned_cpu_profile_without_claiming_ready(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "_inspect_qwen3b_runtime",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("CUDA runtime must not be called")))
    cfg = RegistryConfig(mode="local", roles={"local": "gguf-qwen2.5-vl-3b"}, standard_cpu_mode=True)
    row = registry.registry_model_status("gguf-qwen2.5-vl-3b", cfg=cfg)
    assert row["execution_mode"] == "cpu"
    assert row["runnable_for_generation"] is False
    assert "no separately validated Standard CPU profile" in row["reason"]
    assert "CUDA" not in row["readiness_reason"]

    cpu_cfg = RegistryConfig(mode="local", roles={"local": "gguf-qwen2.5-vl-3b-cpu"}, standard_cpu_mode=True)
    cpu_row = registry.registry_model_status("gguf-qwen2.5-vl-3b-cpu", cfg=cpu_cfg,
        resource_snapshot={"host_ram_available_gib": 8.0, "system_commit_limit_gib":16.0,
            "system_commit_available_gib":8.0,"system_commit_used_percent":50.0,
            "windows_memory_load_percent":60.0,"captured_at_utc":
            __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()})
    assert cpu_row["execution_mode"] == "cpu"
    assert cpu_row["installed"] is True
    assert cpu_row["runnable_for_generation"] is False
    assert cpu_row["selectable_for_verification"] is False
    assert cpu_row["resource_requirements"]["cuda_required"] is False
    assert cpu_row["resource_requirements"]["gpu_vram_required"] is False
    assert any(token in cpu_row["readiness_reason"].lower() for token in ("server", "port"))
    assert "smoke" not in cpu_row["readiness_reason"].lower()


def test_standard_cpu_qwen_registry_readiness_does_not_require_smoke_receipt():
    import src.model_registry as registry
    key = "gguf-qwen2.5-vl-3b-cpu"
    cfg = RegistryConfig(mode="local", roles={"local": key}, standard_cpu_mode=True)
    result = {
        "installed": True, "compatible": True, "server_running": True,
        "server_runtime_ready": True, "server_runtime_status": "Ready",
        "supported_backend": "llama.cpp local", "reason": "runtime checks passed",
        "executable_path": __import__("sys").executable,
        "resource_requirements": {"current_snapshot": {"host_ram_available_gib": 5.0,
            "gpu_available": False}, "minimum_available_ram_gib": 3.0},
        "runtime_package_availability": {"llama-server.exe": True},
        "last_successful_cpu_image_smoke": None,
        "verification_adapter_status": "Registered for self-verification",
    }
    ready = registry._enrich_model_readiness(key, cfg, result)
    assert ready["runnable_for_generation"] is True
    assert ready["selectable_for_verification"] is True
    assert ready["readiness_status"] == "Ready"
    assert ready["last_successful_cpu_image_smoke"] is None


def test_standard_cpu_cross_model_inventory_does_not_add_qwen_estimate_twice(monkeypatch):
    import src.model_registry as registry
    cfg = RegistryConfig(mode="local", standard_cpu_mode=True,
        roles={"local": "gguf-qwen2.5-vl-3b-cpu"})

    def ready_candidate(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
            "model_id": spec.model_id, "family": spec.family,
            "supports_image_input": spec.supports_image_input,
            "supported_for_verification": spec.verification_supported,
            "supported_backend": spec.kind, "verification_adapter_status": "Compatible",
            "installed": True, "compatible": True, "selectable_for_verification": True,
            "readiness_status": "Ready", "hardware_readiness": "Ready",
            "local_installation_status": "Installed", "availability": "Selectable",
            "resource_requirements": {"available_cpu_ram_gb": 5.2,
                "estimated_complete_operation_system_ram_delta_gb": 2.005},
            "reason": "", "readiness_reason": ""}

    monkeypatch.setattr(registry, "registry_model_status", ready_candidate)
    rows = registry.verification_registry_rows(cfg=cfg,
        generator_key="gguf-qwen2.5-vl-3b-cpu")
    by_key = {row["registry_key"]: row for row in rows}
    smol = by_key["smolvlm"]
    assert smol["supports_image_input"] is True
    assert smol["selectable_for_verification"] is True
    assert smol["resource_requirements"]["combined_cross_model_required_available_ram_gib"] is None
    assert smol["resource_requirements"]["combined_cross_model_operation_ram_delta_gib_informational"] == 2.005
    assert "generator is released" in smol["resource_requirements"]["cross_model_memory_basis"]


def test_standard_cpu_gguf_hardware_preflight_never_initializes_cuda(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "default_backend",
        lambda: (_ for _ in ()).throw(AssertionError("Standard CPU must not probe CUDA")))
    spec = registry._standard_cpu_spec(
        RegistryConfig(mode="local", standard_cpu_mode=True), "gguf-qwen2.5-vl-3b-cpu")
    model = registry.make_vlm(spec)
    result = registry.model_hardware_preflight(model, registry.MemoryPolicy(),
        include_alternatives=False, standard_cpu_mode=True)
    assert result["selected_device"] == "cpu"
    assert result["current_free_vram_gb"] is None
    assert result["resource_policy"] == "tavci-standard-cpu-sequential-v2"
    assert result["required_ram_reserve_gb"] is None
    assert result["windows_ram_reserve_gib_informational"] == 3.0
    model.unload()


def test_cpu_gguf_profile_is_rejected_outside_standard_nonresearch_mode():
    from src.model_registry import build_toolbox, registry_model_status
    key = "gguf-qwen2.5-vl-3b-cpu"
    cfg = RegistryConfig(mode="local", roles={"local":key}, standard_cpu_mode=False)
    row = registry_model_status(key, cfg=cfg)
    assert row["runnable_for_generation"] is False
    assert "restricted to non-research Standard mode" in row["reason"]
    toolbox, report = build_toolbox(cfg)
    assert toolbox is None
    assert report.failure["error_category"] == "cpu_profile_wrong_mode"


def test_standard_cpu_resolves_hf_generation_and_verifier_explicitly_to_cpu():
    from src.model_registry import _standard_cpu_spec
    cfg = RegistryConfig(mode="local", standard_cpu_mode=True)
    cpu_spec = _standard_cpu_spec(cfg, "smolvlm")
    assert cpu_spec.options["device"] == "cpu"
    assert cpu_spec.options["quantization"] is None
    assert cpu_spec.options["local_files_only"] is True


@pytest.mark.parametrize("available_ram", [0.1, 2.99, 4.08, 4.09])
def test_standard_cpu_model_preflight_keeps_estimates_informational_and_no_vram_gate(
        monkeypatch, available_ram):
    import src.model_registry as registry
    from src.gpu_memory import MemoryPolicy
    monkeypatch.setattr(registry, "system_ram_bytes", lambda: (16 * 1024**3, int(available_ram * 1024**3)))
    monkeypatch.setattr(registry, "process_ram_bytes", lambda: (int(0.2 * 1024**3), int(available_ram * 1024**3)))
    class Model:
        model_id = "HuggingFaceTB/SmolVLM-Instruct"
        params_b = 0.1
        quantization = None
        device = "cpu"
        cpu_offload = False
        device_hint = "cpu"
        def estimate_vram_gb(self): return 0.1
    result = registry.model_hardware_preflight(
        Model(), MemoryPolicy(cpu_fallback="never", ram_reserve_gb=3.0), include_alternatives=False,
        standard_cpu_mode=True)
    assert result["can_load"] is True
    assert result["selected_device"] == "cpu"
    assert result["resource_policy"] == "tavci-standard-cpu-sequential-v2"
    assert result["memory_estimate_is_admission_gate"] is False
    assert result["required_ram_reserve_gb"] is None


def test_standard_cpu_cross_model_inventory_does_not_block_on_combined_ram_estimates(monkeypatch):
    from types import SimpleNamespace
    import src.model_registry as registry

    cfg = registry.RegistryConfig(mode="local", standard_cpu_mode=True)
    monkeypatch.setattr(registry, "make_vlm", lambda spec, *args, **kwargs: SimpleNamespace(model_id=spec.model_id))
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda *args, **kwargs: {
        "estimated_complete_operation_system_ram_delta_gb": 1.0,
        "available_cpu_ram_gb": 4.5, "can_load": True, "selected_device": "cpu"})

    def ready_row(key, *, cfg=None, generator_key=None):
        spec = cfg.spec(key)
        return {"registry_key": key, "model_id": spec.model_id,
                "display_name": spec.display_name or key, "family": spec.family,
                "supports_image_input": True, "supported_for_verification": True,
                "installed": True, "compatible": True, "selectable_for_verification": True,
                "readiness_status": "Ready", "readiness_reason": "mock ready",
                "hardware_readiness": "Ready",
                "resource_requirements": {"estimated_complete_operation_system_ram_delta_gb": 1.0,
                                           "available_cpu_ram_gb": 4.5}}
    monkeypatch.setattr(registry, "registry_model_status", ready_row)
    rows = registry.verification_registry_rows(cfg=cfg, generator_key="qwen2.5-vl-3b")
    smol = next(row for row in rows if row["registry_key"] == "smolvlm")
    assert smol["selectable_for_verification"] is True
    assert smol["resource_requirements"]["combined_cross_model_required_available_ram_gib"] is None
    assert smol["resource_requirements"]["combined_cross_model_operation_ram_delta_gib_informational"] == 2.0
    assert smol["cross_model_execution"] == "sequential_generator_release_then_verifier"
