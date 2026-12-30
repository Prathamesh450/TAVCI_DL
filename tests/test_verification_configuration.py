"""Verification strategy configuration tests; model construction is mocked/local-only."""
import json
from pathlib import Path

import pytest

from src.model_registry import CATALOG, ModelSpec, RegistryConfig, build_toolbox, verification_model_keys
from src.stubs import ScriptedVLM
from src.verification import VerificationConfiguration, validate_model_pair


def _scripted(spec, *args, **kwargs):
    model = ScriptedVLM(spec.model_id, spec.family)
    model.registry_key = spec.key
    model.revision = spec.revision
    model.checkpoint_identity = {
        "registry_key": spec.key, "model_id": spec.model_id,
        "revision": spec.revision or "unversioned", "family": spec.family,
        "backend": spec.kind, "quantization": spec.quantization,
    }
    return model


def test_verification_configuration_requires_explicit_cross_model_identity():
    self_config = VerificationConfiguration.from_mapping({"strategy": "self", "verifier_model_id": None})
    assert self_config.enabled and self_config.strategy == "self"
    with pytest.raises(ValueError, match="requires verifier_model_id"):
        VerificationConfiguration.from_mapping({"strategy": "cross_model"})
    with pytest.raises(ValueError, match="must not select a second"):
        VerificationConfiguration.from_mapping({"strategy": "self", "verifier_model_id": "smolvlm"})
    disabled = VerificationConfiguration.from_mapping({"enabled": False, "strategy": "self"})
    assert disabled.enabled is False


def test_cross_model_identity_ignores_alias_and_quantization():
    generation = ModelSpec("g", "hf_local", "org/checkpoint", family="vision", revision="a" * 40,
                           quantization="4bit", supports_image_input=True, verification_supported=True)
    verifier_alias = ModelSpec("different-alias", "hf_local", "org/checkpoint", family="vision",
                              revision="a" * 40, quantization="8bit", supports_image_input=True,
                              verification_supported=True)
    with pytest.raises(ValueError, match="same underlying checkpoint"):
        validate_model_pair("cross_model", generation, verifier_alias)
    different = ModelSpec("other", "hf_local", "org/other", family="other", revision="b" * 40,
                          supports_image_input=True, verification_supported=True)
    validate_model_pair("cross_model", generation, different)


def test_cross_model_rejects_unimplemented_or_image_less_registry_entry():
    generation = CATALOG["qwen2.5-vl-3b"]
    with pytest.raises(ValueError, match="no registered"):
        validate_model_pair("cross_model", generation, CATALOG["qwen3-vl-8b"])
    image_less = ModelSpec("text-only", "hf_local", "org/text", verification_supported=True)
    with pytest.raises(ValueError, match="does not support image"):
        validate_model_pair("cross_model", generation, image_less)


def test_verifier_registry_offers_only_implemented_image_verification_paths():
    keys = verification_model_keys()
    assert {"qwen2.5-vl-3b", "qwen2.5-vl-7b", "llava-1.5-7b", "smolvlm"} <= set(keys)
    assert "qwen3-vl-8b" not in keys
    assert all(CATALOG[key].kind == "hf_local" and CATALOG[key].supports_image_input
               and CATALOG[key].verification_supported for key in keys)


def test_registry_status_explains_image_model_without_verification_path(monkeypatch):
    import src.model_registry as registry

    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: {
        "registry_key": key, "supported_for_verification": CATALOG[key].verification_supported,
        "installed": False, "compatible": False, "reason": "test cache state"})
    rows = registry.verification_registry_rows(generator_key="qwen2.5-vl-3b")
    qwen3 = next(row for row in rows if row["registry_key"] == "qwen3-vl-8b")
    assert qwen3["compatible"] is False
    assert qwen3["compatibility_status"] == "unsupported verifier path"
    assert "No registered structured image-claim verification path" in qwen3["reason"]


def test_self_verification_reuses_generation_instance_without_loading_models(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "make_vlm", _scripted)
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda *args, **kwargs: {"can_load": True})
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="self")
    toolbox, report = build_toolbox(cfg)
    assert toolbox is not None
    assert toolbox.verifier is toolbox.generator
    assert toolbox.verification_strategy == "self"
    assert any(row.status == "self_verification_same_instance" for row in report.roles)


def test_cross_model_requires_cached_model_and_never_falls_back_to_self(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *args, **kwargs:
                        (False, "not installed locally", "offline cache miss"))
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id="smolvlm")
    toolbox, report = build_toolbox(cfg)
    assert toolbox is None
    assert any("no download was attempted" in message for message in report.messages)


def test_cross_model_builds_distinct_registry_selected_model_without_fallback(monkeypatch):
    import src.model_registry as registry
    monkeypatch.setattr(registry, "make_vlm", _scripted)
    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *args, **kwargs:
                        (True, "installed locally", "C:/mock/offline/snapshot"))
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda *args, **kwargs: {"can_load": True})
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id="smolvlm")
    toolbox, _ = build_toolbox(cfg)
    assert toolbox is not None
    assert toolbox.verifier is not toolbox.generator
    assert toolbox.verification_strategy == "cross_model"
    assert toolbox.verifier.registry_key == "smolvlm"
    assert cfg.spec("smolvlm").options["device"] == "cuda"


def test_unpinned_cached_verifier_uses_resolved_snapshot_commit_as_checkpoint(monkeypatch, tmp_path):
    import src.model_registry as registry
    commit = "c" * 40
    snapshot = tmp_path / "models--llava" / "snapshots" / commit
    snapshot.mkdir(parents=True)
    monkeypatch.setattr(registry, "make_vlm", _scripted)
    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *args, **kwargs:
                        (True, "installed locally", str(snapshot)))
    monkeypatch.setattr(registry, "model_hardware_preflight", lambda *args, **kwargs: {"can_load": True})
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id="llava-1.5-7b")
    toolbox, _ = build_toolbox(cfg)
    assert toolbox is not None
    assert toolbox.verifier.revision == commit
    assert toolbox.verifier.checkpoint_identity["revision"] == commit


def test_versioned_config_examples_are_explicit_and_preserve_base_selector_settings():
    root = Path(__file__).resolve().parents[1]
    base = json.loads((root / "configs/tavci_ablation_pilot24_v1.2.0.json").read_text(encoding="utf-8"))
    for strategy, verifier in (("self", None), ("cross_model", "smolvlm")):
        name = f"tavci_ablation_pilot24_verification_{strategy}_v1.3.0.json"
        config = json.loads((root / "configs" / name).read_text(encoding="utf-8"))
        assert config["verification"]["strategy"] == strategy
        assert config["verification"]["verifier_model_id"] == verifier
        for key in ("selector_weights", "uncertainty_selector_weights", "targeted_claim_limit",
                    "targeted_inspection_call_budget", "random_seed", "transformations"):
            assert config[key] == base[key]
