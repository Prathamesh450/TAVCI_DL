from src.model_registry import RegistryConfig, build_toolbox


def test_verifier_installation_failure_has_structured_diagnostic_and_no_fallback(monkeypatch):
    import src.model_registry as registry

    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *args, **kwargs:
                        (False, "not installed locally", "offline cache miss"))
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id="smolvlm")
    toolbox, report = build_toolbox(cfg)
    assert toolbox is None
    assert report.failure == {
        "stage": "verifier_installation", "error_category": "verifier_not_installed",
        "model_id": "smolvlm",
        "explanation": next(message for message in report.messages if "no download was attempted" in message),
        "corrective_action": "Use the existing approved local installation workflow, then refresh model status. No download was attempted.",
    }
    assert report.to_dict()["failure"] == report.failure


def test_missing_verifier_has_structured_failure_and_does_not_fall_back():
    cfg = RegistryConfig(mode="local", roles={"generator": "qwen2.5-vl-3b"},
                         verification_strategy="cross_model", verifier_model_id=None)
    toolbox, report = build_toolbox(cfg)
    assert toolbox is None
    assert report.failure["stage"] == "verifier_resolution"
    assert report.failure["error_category"] == "verifier_not_selected"
    assert report.failure["model_id"] == ""
    assert "explicitly selected" in report.failure["explanation"]
    assert "no fallback" in report.failure["corrective_action"]
