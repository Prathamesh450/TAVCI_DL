"""Headless test of the Visual Understanding page (DEMO backend only: scripted doubles, no models, no network)."""
from pathlib import Path
import io
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

PAGE = str(Path(__file__).resolve().parent.parent / "pages" / "1_Visual_Understanding.py")


def _demo():
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    next(w for w in at.sidebar.radio if w.label == "Backend").set_value("Demo (scripted test doubles)").run()
    return at


def test_demo_banner_and_flow():
    at = _demo()
    assert not at.exception
    assert any("DEMO MODE" in w.value for w in at.warning)
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    next(b for b in at.button if b.label == "Analyse").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("SIMULATED" in w.value for w in at.warning)
    assert len(at.tabs) == 6
    assert any(b.label.startswith("Download full analysis") for b in at.get("download_button"))
    assert any(s.value == "Enhancement transformation provenance" for s in at.subheader)
    assert not any(s.value == "TAVCI claim changes across image views" for s in at.subheader)


def test_demo_tavci_views_and_trajectory_panel():
    at = _demo()
    check = next(w for w in at.sidebar.checkbox if w.label == "Run four-view TAVCI analysis")
    check.set_value(True).run()
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    next(b for b in at.button if b.label == "Analyse").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Claim trajectories" in m.value for m in at.markdown)


def test_local_only_stack_has_no_cloud_controls():
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception
    assert not any("Kaggle" in w.label or "Execution target" in w.label for w in at.sidebar.selectbox)
    assert not any("Kaggle" in b.label for b in at.button)
    assert [w.value for w in at.sidebar.selectbox if w.label == "Model stack"][0] in {"baseline", "local"}


def test_app_test_corrupt_upload_shows_actionable_error_without_crashing():
    at = _demo()
    _click(at, "Use a sample image")
    _click(at, "Analyse")
    assert "vu_result" in at.session_state
    at.file_uploader[0].upload("corrupt.png", b"not an image", "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Could not decode image" in e.value for e in at.error)
    assert "vu_result" not in at.session_state


def test_visual_understanding_valid_upload_renders_formats_and_exports():
    from src.output_formats import FORMATS
    image_bytes = io.BytesIO()
    Image.new("RGB", (32, 24), color=(120, 80, 40)).save(image_bytes, format="PNG")
    at = _demo()
    assert at.file_uploader[0].proto.max_upload_size_mb == 50
    at.file_uploader[0].upload("scene.png", image_bytes.getvalue(), "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    _click(at, "Analyse")
    assert any("SIMULATED" in w.value for w in at.warning)
    result = at.session_state["vu_result"][1]
    assert "original" in result.candidates and len(result.candidates) > 1
    assert "original" in result.view_images and any(k != "original" for k in result.view_images)
    raw_caption = result.candidates[result.selected].caption
    assert raw_caption and any(raw_caption in m.value for m in at.markdown)
    assert any("Verification:" in m.value and "self-verification" in m.value.lower() for m in at.info)
    assert any(w.label == "Inspect evidence for claim" for w in at.selectbox)
    assert any(s.value == "Enhancement transformation provenance" for s in at.subheader)
    assert {b.label for b in at.get("download_button")} >= {
        "Download full analysis (JSON)", "Download claims (CSV)"}
    assert len(at.tabs) == 6
    output_format = next(w for w in at.radio if w.label == "Output format")
    for fmt in FORMATS:
        output_format.set_value(fmt).run()
        assert not at.exception, [e.value for e in at.exception]
    # Reruns preserve the uploaded input and completed result.
    at.run()
    assert not at.exception and "vu_result" in at.session_state


def test_app_test_renders_distinct_original_selected_and_reconstructed_captions():
    at = _demo()
    _click(at, "Use a sample image")
    _click(at, "Analyse")
    assert not at.exception, [e.value for e in at.exception]
    key, result = at.session_state["vu_result"]
    result.caption_reconstruction = {
        "text": "The image shows a blue square.", "status": "reconstructed",
        "policy_id": "tavci-evidence-guided-reconstruction-v1", "model_assisted": False,
        "human_verified": False,
        "validation": {"status": "passed", "caption_change_status": "no_supported_caption_change_identified"},
        "content_plan": {"retained": [{"assertion_key": "fixture", "claim_id": "c1",
            "claim": "a blue square", "decision": "retain", "reason": "synthetic UI contract",
            "sources": [{"candidate": "original"}]}]},
    }
    at.session_state["vu_result"] = (key, result)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(item.value == "Original caption" for item in at.subheader)
    assert any(item.value == "Selected candidate caption" for item in at.subheader)
    assert any(item.value == "Evidence-guided revised caption" for item in at.subheader)
    assert any("The image shows a blue square." in item.value for item in at.get("markdown") + at.get("write"))
    assert any(item.value == "Caption changes and evidence ledger" for item in at.subheader)

    result.caption_reconstruction = {
        "text": "", "status": "no_supported_change",
        "policy_id": "tavci-evidence-guided-reconstruction-v2", "model_assisted": True,
        "human_verified": False,
        "validation": {"status": "not_run", "reason": "No claim passed positive original-image evidence admission; no revised caption was emitted."},
        "content_plan": {"retained": [], "added": [], "removed_contradicted": [],
                         "omitted_uncertain": [], "qualified": [], "unresolved": [], "not_assessed": []},
    }
    at.session_state["vu_result"] = (key, result)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("No claim passed positive original-image evidence admission" in item.value for item in at.info)
    assert not any("did not pass its content validation" in item.value for item in at.warning)


def test_visual_sample_selection_survives_reruns_with_old_upload_widget_value():
    image_bytes = io.BytesIO()
    Image.new("RGB", (32, 24), color=(250, 10, 10)).save(image_bytes, format="PNG")
    at = _demo()
    at.file_uploader[0].upload("uploaded.png", image_bytes.getvalue(), "image/png").run()
    _click(at, "Use a sample image")
    sample_bytes = at.session_state["vu_bytes"]
    assert sample_bytes != image_bytes.getvalue()
    at.run()
    assert at.session_state["vu_bytes"] == sample_bytes
    assert at.session_state["vu_image_source"] == "sample"


def test_visual_understanding_uploader_restricts_unsupported_extensions():
    at = _demo()
    assert set(at.file_uploader[0].proto.type) == {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def test_verification_ui_is_registry_driven_and_preserves_cross_selection(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    st.cache_data.clear()

    def status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "family": spec.family,
                "architecture": spec.architecture, "parameter_size": spec.parameter_size,
                "quantization": "none", "supported_backend": "Transformers local",
                "supports_image_input": True, "supported_for_generation": spec.generation_supported,
                "supported_for_verification": spec.verification_supported,
                "installed": True, "compatible": True,
                "installation_status": "installed locally", "compatibility_status": "compatible",
                "local_installation_status": "Installed",
                "verification_adapter_status": "Compatible" if spec.verification_supported else "Adapter unavailable",
                "hardware_readiness": "Ready", "readiness_status": "Ready" if spec.verification_supported else "Adapter unavailable",
                "availability": "Selectable" if spec.verification_supported else "Unavailable",
                "selectable_for_verification": bool(spec.verification_supported and spec.supports_image_input),
                "runnable_for_generation": bool(spec.generation_supported),
                "family_warning": ("Distinct checkpoint, same model family; family-level independence is not claimed."
                                   if key == "llava-1.5-7b" else ""),
                "resource_requirements": {}, "reason": "", "readiness_reason": ""}

    monkeypatch.setattr(registry, "registry_model_status", status)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs:
        [status("smolvlm"), status("llava-1.5-7b")])
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    next(w for w in at.sidebar.radio if w.label == "Backend").set_value("Demo (scripted test doubles)").run()
    next(button for button in at.button if button.label == "Use a sample image").click().run()
    strategy = next(w for w in at.sidebar.radio if w.label == "Verification strategy")
    assert strategy.value == "self"
    strategy.set_value("cross_model").run()
    verifier = next(w for w in at.sidebar.selectbox if w.label == "Verification model")
    assert len(verifier.options) == 3  # explicit empty choice plus every registry candidate
    candidate_table = next(frame.value for frame in at.dataframe
                           if "Selectable now" in frame.value.columns)
    assert {"Size", "Quantization", "Backend", "Installed"} <= set(candidate_table.columns)
    assert "Select a verifier explicitly" == verifier.options[0]
    assert "SmolVLM-Instruct" in verifier.options[1]
    assert "LLaVA 1.5 7B" in verifier.options[2]
    verifier.set_value("llava-1.5-7b").run()
    assert any("family-level independence is not claimed" in w.value for w in at.warning)
    strategy = next(w for w in at.sidebar.radio if w.label == "Verification strategy")
    strategy.set_value("self").run()
    strategy = next(w for w in at.sidebar.radio if w.label == "Verification strategy")
    strategy.set_value("cross_model").run()
    verifier = next(w for w in at.sidebar.selectbox if w.label == "Verification model")
    assert verifier.value == "llava-1.5-7b"
    assert any("Demo mode uses scripted test doubles" in element.value for element in at.error)
    readiness_df = next(element.value for element in at.dataframe if "Check" in element.value.columns)
    readiness_statuses = dict(zip(readiness_df["Check"], readiness_df["Status"]))
    assert {"Inference server", "Multimodal projector", "CUDA runtime attestation",
            "RAM and VRAM", "Verification strategy", "Verification model", "Uploaded image"} <= set(readiness_statuses)
    assert readiness_statuses["Verification model"] == "Ready"
    analyse = next(button for button in at.button if button.label == "Analyse")
    assert analyse.disabled


def test_verification_ui_keeps_blocked_registry_choices_visible(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    st.cache_data.clear()

    def status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "family": spec.family,
                "architecture": spec.architecture, "parameter_size": spec.parameter_size,
                "supports_image_input": True, "supported_for_verification": spec.verification_supported,
                "installed": False, "compatible": False,
                "installation_status": "not installed locally", "local_installation_status": "Missing",
                "verification_adapter_status": "Adapter unavailable" if not spec.verification_supported else "Registered; not installed",
                "hardware_readiness": "Unknown", "readiness_status": "Adapter unavailable" if not spec.verification_supported else "Not installed",
                "availability": "Unavailable", "selectable_for_verification": False,
                "runnable_for_generation": False, "resource_requirements": {},
                "reason": "mock local cache miss", "readiness_reason": "mock local cache miss"}

    monkeypatch.setattr(registry, "registry_model_status", status)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs:
                        [status(key) for key in ("qwen2.5-vl-3b", "qwen3-vl-8b", "smolvlm")])
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    next(w for w in at.sidebar.radio if w.label == "Backend").set_value("Demo (scripted test doubles)").run()
    strategy = next(w for w in at.sidebar.radio if w.label == "Verification strategy")
    strategy.set_value("cross_model").run()
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    assert not at.exception, [e.value for e in at.exception]
    verifier = next(w for w in at.sidebar.selectbox if w.label == "Verification model")
    assert len(verifier.options) == 4
    assert any("Qwen2.5-VL-3B-Instruct" in option for option in verifier.options)
    assert any("Qwen3-VL-8B-Instruct" in option for option in verifier.options)
    assert any("SmolVLM-Instruct" in option for option in verifier.options)
    verifier.set_value("qwen2.5-vl-3b").run()
    assert at.session_state["vu_verification_selected_model_id"] == "qwen2.5-vl-3b"
    next(widget for widget in at.sidebar.radio if widget.label == "Verification strategy").set_value("self").run()
    next(widget for widget in at.sidebar.radio if widget.label == "Verification strategy").set_value("cross_model").run()
    verifier = next(widget for widget in at.sidebar.selectbox if widget.label == "Verification model")
    assert verifier.value == "qwen2.5-vl-3b"
    validation_errors = [e.value for e in at.error if "Analysis unavailable:" in e.value]
    assert len(validation_errors) == 1
    assert "selected verifier" in validation_errors[0]
    assert any("Verification model readiness" in h.value for h in at.subheader)
    assert any("Dependency requirements" in e.label for e in at.expander)
    assert any("Diagnostics" in e.label for e in at.expander)
    assert next(b for b in at.button if b.label == "Analyse").disabled


def test_standard_cpu_ui_runs_mocked_caption_claim_and_verification_flow(monkeypatch):
    """Actual page integration with scripted model doubles; no weights or inference are used."""
    import io
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    from src.ui_helpers import demo_toolbox
    from src.usage import UsageTracker

    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "smolvlm")
    resources = {"host_ram_available_gib": 3.0, "gpu_available": False,
                 "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
                 "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
                 "captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                 "gpu_vram_free_gib": None, "gpu_vram_total_gib": None,
                 "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None}
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: dict(resources))
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda: dict(resources))
    lease_releases = []
    monkeypatch.setattr(llama_backend, "release_session_server_lease",
                        lambda session: lease_releases.append("released"))
    calls = {}

    def status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "family": spec.family,
                "architecture": spec.architecture, "supported_backend": "Transformers local",
                "supports_image_input": True, "supported_for_verification": spec.verification_supported,
                "installed": True, "compatible": True, "runnable_for_generation": True,
                "installation_status": "installed locally", "local_installation_status": "Installed",
                "verification_adapter_status": "Compatible" if spec.verification_supported else "Adapter unavailable",
                "hardware_readiness": "Ready", "readiness_status": "Ready" if spec.verification_supported else "Adapter unavailable",
                "selectable_for_verification": bool(spec.verification_supported),
                "resource_requirements": {"minimum_available_ram_gib_for_verification": 3.0,
                                          "estimated_complete_operation_system_ram_delta_gb": 0.0,
                                          "available_cpu_ram_gb": resources["host_ram_available_gib"]},
                "reason": "mock CPU-ready adapter", "readiness_reason": "mock CPU-ready adapter"}

    monkeypatch.setattr(registry, "registry_model_status", status)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [status("smolvlm")])

    def build(cfg):
        calls["standard_cpu_mode"] = cfg.standard_cpu_mode
        calls["verification_prompt_version"] = cfg.verification_prompt_version
        toolbox = demo_toolbox(UsageTracker())
        toolbox.verifier = toolbox.generator
        toolbox.verification_strategy = "self"
        return toolbox, None

    monkeypatch.setattr(registry, "build_toolbox", build)
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Execution mode: CPU" in item.value for item in at.sidebar.info)
    assert any("CPU" == row["Status"] for frame in at.dataframe for _, row in frame.value.iterrows()
               if "Check" in frame.value.columns and row["Check"] == "Execution backend")
    image_bytes = io.BytesIO()
    Image.new("RGB", (32, 24), (30, 80, 120)).save(image_bytes, format="PNG")
    at.file_uploader[0].upload("cpu-standard-test.png", image_bytes.getvalue(), "image/png").run()
    analyse = next(button for button in at.button if button.label == "Analyse")
    assert analyse.disabled is False
    analyse.click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert calls["standard_cpu_mode"] is True
    assert calls["verification_prompt_version"] == "development-neutral-observation-first-v1"
    assert "vu_result" in at.session_state
    assert at.session_state["vu_result"][1].simulated is True
    assert any("SIMULATED" in warning.value for warning in at.warning)
    assert lease_releases == []


def test_cross_model_analyse_uses_explicit_registry_choice_without_fallback(monkeypatch):
    """Full UI Analyse path with scripted doubles; no model weights or network are used."""
    import io
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    from src.stubs import ScriptedVLM
    from src.ui_helpers import demo_toolbox
    from src.usage import UsageTracker

    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "smolvlm")
    resources = {"host_ram_available_gib": 6.0, "gpu_available": False,
                 "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
                 "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
                 "captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                 "gpu_vram_free_gib": None, "gpu_vram_total_gib": None,
                 "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None}
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: dict(resources))
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda: dict(resources))
    def ready_row(key):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
            "model_id": spec.model_id, "family": spec.family,
            "architecture": spec.architecture, "supported_backend": "Transformers local",
            "supports_image_input": True, "supported_for_verification": spec.verification_supported,
            "installed": True, "compatible": True, "runnable_for_generation": True,
            "installation_status": "installed locally", "local_installation_status": "Installed",
            "verification_adapter_status": "Compatible" if spec.verification_supported else "Adapter unavailable",
            "hardware_readiness": "Ready", "readiness_status": "Ready" if spec.verification_supported else "Adapter unavailable",
            "selectable_for_verification": bool(spec.verification_supported and spec.supports_image_input),
            "resource_requirements": {"minimum_available_ram_gib_for_verification": 3.0,
                "estimated_complete_operation_system_ram_delta_gb": 0.0,
                "available_cpu_ram_gb": resources["host_ram_available_gib"]},
            "reason": "offline scripted readiness fixture", "readiness_reason": "offline scripted readiness fixture"}

    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: ready_row(key))
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [ready_row("qwen2.5-vl-3b")])
    captured = {}

    def build(cfg):
        captured["strategy"] = cfg.verification_strategy
        captured["verifier_id"] = cfg.verifier_model_id
        toolbox = demo_toolbox(UsageTracker())
        verifier = ScriptedVLM("qwen2.5-vl-3b", "qwen2.5-vl",
            default='{"verdict":"supported","visible_evidence":"scripted fixture","explanation":"test only"}')
        toolbox.verifier = verifier
        toolbox.verification_strategy = "cross_model"
        toolbox.verification_prompt_version = cfg.verification_prompt_version
        captured["toolbox"] = toolbox
        captured["verifier"] = verifier
        return toolbox, None

    monkeypatch.setattr(registry, "build_toolbox", build)
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception, [error.value for error in at.exception]
    strategy = next(widget for widget in at.sidebar.radio if widget.label == "Verification strategy")
    strategy.set_value("cross_model").run()
    verifier_picker = next(widget for widget in at.sidebar.selectbox if widget.label == "Verification model")
    verifier_picker.set_value("qwen2.5-vl-3b").run()
    image_bytes = io.BytesIO()
    Image.new("RGB", (32, 24), (40, 90, 150)).save(image_bytes, format="PNG")
    at.file_uploader[0].upload("cross-model-fixture.png", image_bytes.getvalue(), "image/png").run()
    analyse = next(button for button in at.button if button.label == "Analyse")
    assert not analyse.disabled
    analyse.click().run()
    assert not at.exception, [error.value for error in at.exception]
    assert captured["strategy"] == "cross_model"
    assert captured["verifier_id"] == "qwen2.5-vl-3b"
    assert captured["verifier"] is not captured["toolbox"].generator
    assert at.session_state["vu_verification_selected_model_id"] == "qwen2.5-vl-3b"
    assert "vu_result" in at.session_state, [element.value for element in at.error]
    assert at.session_state["vu_result"][1].simulated is True


def test_standard_cpu_ui_does_not_gate_low_ram_or_require_cuda(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend

    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "smolvlm")
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: {
        "host_ram_available_gib": 2.99, "gpu_available": False,
        "gpu_vram_free_gib": None, "gpu_vram_total_gib": None,
        "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None})
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda: {
        "host_ram_available_gib": 2.99, "gpu_available": False,
        "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
        "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
        "gpu_vram_free_gib": None, "gpu_vram_total_gib": None})
    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: {
        "registry_key": key, "display_name": key, "model_id": registry.CATALOG[key].model_id,
        "supports_image_input": True, "installed": True, "compatible": True,
        "runnable_for_generation": True, "readiness_status": "Mock ready",
        "resource_requirements": {"minimum_available_ram_gib": 3.0,
                                   "estimated_complete_operation_system_ram_delta_gb": 0.0}})
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [])
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    next(button for button in at.button if button.label == "Use a sample image").click().run()
    frames = [element.value for element in at.dataframe if "Check" in element.value.columns]
    ram_rows = [row for frame in frames for _, row in frame.iterrows() if row["Check"] == "RAM and VRAM"]
    assert ram_rows and ram_rows[-1]["Status"] == "Ready"
    assert "2.99" in ram_rows[-1]["Details"] and "diagnostic" in ram_rows[-1]["Details"].lower()
    assert not any("Insufficient RAM" in str(item.value) for item in at.error)
    assert not at.exception, [error.value for error in at.exception]


def test_standard_cpu_model_picker_exposes_qwen_gguf_without_starting_it(monkeypatch):
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    import streamlit as st
    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "gguf-qwen2.5-vl-3b-cpu")
    snapshot = {"host_ram_total_gib":13.7, "host_ram_available_gib":6.0,
                "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
                "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
                "captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
                "process_rss_gib":0.2, "gpu_available":False,
                "gpu_vram_free_gib":None, "gpu_vram_total_gib":None}
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(snapshot))
    import src.standard_cpu_policy as cpu_policy
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_executable", lambda *a, **k: {"ready":True,"path":"fixture-server.exe"})
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_assets", lambda *a, **k: {"ready":True,"files":[]})
    inspected_ports = []
    def cpu_port_only(port):
        inspected_ports.append(port)
        assert port == 8094
        return {"port":port,"listening":False,"inspection_status":"available"}
    monkeypatch.setattr(llama_backend, "_listener_process_info", cpu_port_only)
    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: {
        "registry_key":key, "display_name":"Qwen2.5-VL-3B GGUF Q4_K_M â€” CPU",
        "model_id":registry.CATALOG[key].model_id, "supported_for_verification":True,
        "supports_image_input":True, "installed":True, "compatible":False,
        "runnable_for_generation":False, "readiness_status":"Insufficient RAM",
        "readiness_reason":"CPU GGUF model plus provisional runtime headroom requires more RAM",
        "reason":"Insufficient RAM", "execution_mode":"cpu",
        "resource_requirements":{"estimated_complete_operation_system_ram_delta_gb":3.884,
            "minimum_available_ram_gib":3.0}, "server_running":False,
        "start_enabled":False, "selectable_for_verification":False,
        "local_installation_status":"Installed"})
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [])
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception, [error.value for error in at.exception]
    picker = next(widget for widget in at.sidebar.selectbox if widget.label == "Local vision-language model")
    assert picker.value == "gguf-qwen2.5-vl-3b-cpu"
    assert any("GGUF Q4_K_M - CPU" in option for option in picker.options)
    next(button for button in at.button if button.label == "Use a sample image").click().run()
    assert not next(button for button in at.button if button.label == "Start Standard CPU Qwen server").disabled
    assert next(button for button in at.button if button.label == "Verify CPU image path (one request)").disabled
    assert next(button for button in at.button if button.label == "Analyse").disabled
    frames = [element.value for element in at.dataframe if "Check" in element.value.columns]
    cpu_admission_rows = [row for frame in frames for _, row in frame.iterrows()
                          if row["Check"] == "CPU start admission"]
    assert cpu_admission_rows and cpu_admission_rows[-1]["Status"] == "Ready"
    assert "informational" in cpu_admission_rows[-1]["Details"]
    assert inspected_ports and set(inspected_ports) == {8094}


@pytest.mark.parametrize("case,expected_status,expected_blocker", [
    ("safe", "Ready", None),
    ("low_ram", "Ready", None),
    ("missing_pressure", "Ready", None),
    ("missing_timestamp", "Ready", None),
    ("stale_timestamp", "Ready", None),
    ("critical_pressure", "Blocked", "system commit pressure is critical"),
])
def test_standard_cpu_app_readiness_uses_full_fresh_windows_snapshot(
        monkeypatch, case, expected_status, expected_blocker):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    import src.standard_cpu_policy as cpu_policy
    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "gguf-qwen2.5-vl-3b-cpu")
    snapshot = {"host_ram_total_gib":13.7,"host_ram_available_gib":5.581,
        "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
        "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
        "captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "gpu_available":False,"gpu_vram_free_gib":None,"gpu_vram_total_gib":None}
    if case == "low_ram": snapshot["host_ram_available_gib"] = 1.94
    if case == "missing_pressure": snapshot["system_commit_used_percent"] = None
    if case == "missing_timestamp": snapshot.pop("captured_at_utc")
    if case == "stale_timestamp": snapshot["captured_at_utc"] = "2000-01-01T00:00:00+00:00"
    if case == "critical_pressure":
        snapshot["system_commit_used_percent"] = 95.0
        snapshot["system_commit_available_gib"] = 0.8
    monkeypatch.setattr(llama_backend,"local_cpu_resource_snapshot",lambda *a,**k:dict(snapshot))
    monkeypatch.setattr(cpu_policy,"verify_cpu_gguf_executable",lambda *a,**k:{"ready":True,"path":"fixture-server.exe"})
    monkeypatch.setattr(cpu_policy,"verify_cpu_gguf_assets",lambda *a,**k:{"ready":True,"files":[]})
    monkeypatch.setattr(llama_backend,"_listener_process_info",lambda port:{
        "port":port,"listening":False,"inspection_status":"available"})
    received = []
    def status(key, **kwargs):
        measured = kwargs["resource_snapshot"]
        received.append(dict(measured))
        admission = cpu_policy.evaluate_standard_cpu_resources(measured)
        return {"registry_key":key,"display_name":"Qwen CPU","model_id":registry.CATALOG[key].model_id,
            "installed":True,"compatible":admission["ready"],"runnable_for_generation":False,
            "readiness_status":"Ready" if admission["ready"] else "Blocked",
            "readiness_reason":"; ".join(admission["blockers"]),"supported_for_verification":True,
            "supports_image_input":True,"execution_mode":"cpu","server_running":False,
            "resource_requirements":{"admission":admission,"current_snapshot":measured}}
    monkeypatch.setattr(registry,"registry_model_status",status)
    monkeypatch.setattr(registry,"verification_registry_rows",lambda **kwargs:[])
    at=AppTest.from_file(PAGE,default_timeout=180).run()
    assert not at.exception,[error.value for error in at.exception]
    next(button for button in at.button if button.label=="Use a sample image").click().run()
    assert received and received[-1].get("system_commit_limit_gib") == 16.0
    assert received[-1].get("windows_memory_load_percent") == 60.0
    frames=[element.value for element in at.dataframe if "Check" in element.value.columns]
    rows={row["Check"]:row for frame in frames for _,row in frame.iterrows()}
    assert rows["RAM and VRAM"]["Status"] == expected_status
    assert rows["Owned endpoint"]["Status"] == "Not started"
    assert rows["CUDA runtime attestation"]["Status"] == "Not required by Standard CPU policy"
    assert not any("owned Qwen server process memory measurement is missing" in str(error.value).lower()
                   for error in at.error)
    if expected_blocker:
        assert expected_status == "Blocked"
    assert next(button for button in at.button if button.label=="Analyse").disabled
    if case == "safe":
        starts = []
        monkeypatch.setattr(llama_backend, "start_session_server",
            lambda session, server, profile: starts.append((server.execution_mode, profile)))
        start_button = next(button for button in at.button if button.label == "Start Standard CPU Qwen server")
        assert not start_button.disabled
        start_button.click().run()
        assert starts == [("cpu", "gguf-qwen2.5-vl-3b-cpu")]
        assert not at.exception, [error.value for error in at.exception]


def test_standard_cpu_readiness_cache_refreshes_for_commit_pressure_and_freshness(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE","local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL","gguf-qwen2.5-vl-3b-cpu")
    resources={"host_ram_total_gib":13.7,"host_ram_available_gib":5.581,
        "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
        "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
        "captured_at_utc":__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "gpu_available":False,"gpu_vram_free_gib":None,"gpu_vram_total_gib":None}
    monkeypatch.setattr(llama_backend,"local_cpu_resource_snapshot",lambda *a,**k:dict(resources))
    observed=[]
    def status(key,**kwargs):
        observed.append(dict(kwargs["resource_snapshot"]))
        return {"registry_key":key,"display_name":"Qwen CPU","model_id":registry.CATALOG[key].model_id,
            "installed":False,"compatible":False,"runnable_for_generation":False,
            "readiness_status":"Not installed","readiness_reason":"fixture","resource_requirements":{}}
    monkeypatch.setattr(registry,"registry_model_status",status)
    monkeypatch.setattr(registry,"verification_registry_rows",lambda **kwargs:[])
    at=AppTest.from_file(PAGE,default_timeout=180).run()
    initial=len(observed)
    assert initial == 1
    at.run()
    assert len(observed) == initial  # unchanged input can use the readiness cache
    resources["system_commit_used_percent"]=94.9
    resources["system_commit_available_gib"]=0.816
    resources["captured_at_utc"]=__import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    at.run()
    assert len(observed) == initial + 1
    assert observed[-1]["system_commit_used_percent"] == 94.9
    resources["captured_at_utc"]="2000-01-01T00:00:00+00:00"
    at.run()
    assert len(observed) == initial + 2
    assert observed[-1]["captured_at_utc"] == "2000-01-01T00:00:00+00:00"
    assert not at.exception,[error.value for error in at.exception]


def test_loaded_standard_cpu_qwen_analyse_is_ready_below_prelaunch_floor_when_pressure_is_healthy(monkeypatch, tmp_path):
    """AppTest proves post-load UI uses OS pressure/owned RSS, not the prelaunch floor."""
    import io
    from types import SimpleNamespace
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    import src.standard_cpu_policy as cpu_policy
    from src.ui_helpers import demo_toolbox
    from src.usage import UsageTracker

    st.cache_data.clear()
    monkeypatch.setenv("EAIC_MODE", "local")
    monkeypatch.setenv("EAIC_LOCAL_MODEL", "gguf-qwen2.5-vl-3b-cpu")
    now = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
    resources = {"host_ram_total_gib":13.7,"host_ram_available_gib":2.5,
        "process_rss_gib":0.7,"server_process_rss_gib":2.4,
        "system_commit_limit_gib":16.0,"system_commit_available_gib":8.0,
        "system_commit_used_percent":50.0,"windows_memory_load_percent":60.0,
        "captured_at_utc":now,"gpu_available":False,"gpu_vram_free_gib":None,
        "gpu_vram_total_gib":None}
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda *a, **k: dict(resources))
    exe, model, projector = tmp_path / "server.exe", tmp_path / "model.gguf", tmp_path / "mmproj.gguf"
    exe.write_bytes(b"fixture"); model.write_bytes(b"model"); projector.write_bytes(b"projector")
    process = SimpleNamespace(pid=24680, poll=lambda: None)
    identity = {"pid":24680,"process_create_time_epoch":12.5,"executable_path":str(exe)}
    server = SimpleNamespace(execution_mode="cpu",port=8094,alias="tavci-qwen2.5-vl-3b-cpu",
        model=model,mmproj=projector,executable=exe,context_size=2048,gpu_layers=0,
        mmproj_offload=False,parallel=1,threads=8,batch_size=512,ubatch_size=128,
        process=process,process_identity=identity,last_successful_cpu_image_smoke=None,
        _cpu_commandline_valid=lambda cmd: True,
        status=lambda:{"running":True,"process_identity":identity,"pid":24680,
            "process_rss_gib":2.4,"model_bytes":5,"mmproj_bytes":9,
            "last_successful_cpu_image_smoke":None},
        cpu_endpoint_readiness=lambda listener=None:{"ready":True,"alias":"tavci-qwen2.5-vl-3b-cpu"})
    monkeypatch.setattr(llama_backend, "shared_server", lambda *a, **k: server)
    monkeypatch.setattr(llama_backend, "_listener_process_info", lambda port:{
        "port":8094,"listening":True,"pid":24680,"process_create_time_epoch":12.5,
        "executable_path":str(exe),"cmdline":["llama-server.exe","--device","none"],
        "inspection_status":"available","rss_gib":2.4})
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_executable", lambda *a, **k:{"ready":True,"path":str(exe)})
    monkeypatch.setattr(cpu_policy, "verify_cpu_gguf_assets", lambda *a, **k:{"ready":True,"files":[]})
    admission = {"ready":True,"blockers":[],"system_commit_used_percent":50.0}
    def status(key, **kwargs):
        return {"registry_key":"gguf-qwen2.5-vl-3b-cpu","display_name":"Qwen2.5-VL-3B GGUF CPU",
            "model_id":"Qwen/Qwen2.5-VL-3B-Instruct-GGUF","family":"qwen2.5-vl",
            "architecture":"Qwen2.5-VL","backend_name":"llama.cpp local CPU",
            "supported_for_verification":True,"supports_image_input":True,"installed":True,
            "compatible":True,"runnable_for_generation":True,"selectable_for_verification":True,
            "readiness_status":"Ready","readiness_reason":"owned CPU endpoint ready",
            "endpoint_health_status":"Healthy; expected alias served","server_pid":24680,
            "server_process_identity":identity,"server_runtime_ready":True,
            "server_runtime_status":"Ready","projector_integrity_status":"Verified",
            "projector_integrity":{"reason":"verified"},"model_integrity":{"reason":"verified"},
            "resource_requirements":{"admission":admission,"minimum_available_ram_gib":3.0,
                "estimated_cpu_working_set_gib":3.884,"estimated_complete_operation_system_ram_delta_gb":0.0,
                "memory_estimate_is_informational":True}}
    monkeypatch.setattr(registry,"registry_model_status",status)
    monkeypatch.setattr(registry,"verification_registry_rows",lambda **kwargs:[])
    monkeypatch.setattr(registry,"build_toolbox",lambda cfg:(demo_toolbox(UsageTracker()),None))
    image_bytes=io.BytesIO(); Image.new("RGB",(32,24),(20,40,60)).save(image_bytes,format="PNG")
    at=AppTest.from_file(PAGE,default_timeout=180).run()
    assert not at.exception,[e.value for e in at.exception]
    assert not any(button.label == "Analyse" for button in at.button)
    at.file_uploader[0].upload("fixture.png",image_bytes.getvalue(),"image/png").run()
    assert not next(button for button in at.button if button.label=="Analyse").disabled
    frames=[el.value for el in at.dataframe if "Check" in el.value.columns]
    rows={row["Check"]:row for frame in frames for _,row in frame.iterrows()}
    assert rows["RAM and VRAM"]["Status"]=="Ready"
    assert "2.5 GiB" in rows["RAM and VRAM"]["Details"]
    assert "informational" in rows["RAM and VRAM"]["Details"]
    assert rows["Generation model"]["Status"]=="Ready"


def test_refresh_model_status_rechecks_cached_local_diagnostics(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend

    st.cache_data.clear()
    calls = {"rows": 0}
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: {
        "host_ram_available_gib": 5.0, "gpu_available": True,
        "gpu_vram_free_gib": 5.0, "gpu_vram_total_gib": 8.0,
        "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None})
    monkeypatch.setattr(llama_backend, "local_cpu_resource_snapshot", lambda: {
        "host_ram_available_gib": 5.0, "gpu_available": False,
        "gpu_vram_free_gib": None, "gpu_vram_total_gib": None})
    monkeypatch.setattr(llama_backend, "_process_resource_usage", lambda pid: (None, None))
    monkeypatch.setattr(llama_backend, "_listener_process_info", lambda port: {})

    def status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "family": spec.family,
                "architecture": spec.architecture, "supports_image_input": True,
                "supported_for_verification": spec.verification_supported,
                "installed": False, "compatible": False,
                "installation_status": "not installed locally", "local_installation_status": "Missing",
                "verification_adapter_status": "Adapter unavailable" if not spec.verification_supported else "Registered",
                "hardware_readiness": "Unknown", "readiness_status": "Not installed",
                "availability": "Unavailable", "selectable_for_verification": False,
                "runnable_for_generation": False, "resource_requirements": {}, "reason": "cache miss"}

    def rows(**kwargs):
        calls["rows"] += 1
        return [status(key) for key in ("qwen2.5-vl-3b", "smolvlm")]

    monkeypatch.setattr(registry, "registry_model_status", status)
    monkeypatch.setattr(registry, "verification_registry_rows", rows)
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    initial = calls["rows"]
    at.run()
    assert calls["rows"] == initial
    next(b for b in at.button if b.label == "Refresh model status").click().run()
    assert calls["rows"] == initial + 1
    assert not at.exception, [e.value for e in at.exception]


def test_resource_changes_invalidate_cached_readiness_on_streamlit_rerun(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama
    st.cache_data.clear()
    calls = {"rows": 0}
    resources = {"host_ram_available_gib": 4.1, "gpu_available": True,
                 "gpu_vram_free_gib": 3.0, "gpu_vram_total_gib": 8.0}
    monkeypatch.setattr(llama, "local_resource_snapshot", lambda: dict(resources))
    monkeypatch.setattr(llama, "local_cpu_resource_snapshot", lambda: dict(resources))
    monkeypatch.setattr(llama, "_listener_process_info", lambda port: {})
    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: {
        "registry_key": key, "display_name": key, "model_id": key,
        "installed": False, "compatible": False, "readiness_status": "Not installed",
        "readiness_reason": "mock", "runnable_for_generation": False,
        "supported_for_verification": False, "supports_image_input": True,
        "resource_requirements": {}})

    def rows(**kwargs):
        calls["rows"] += 1
        return []
    monkeypatch.setattr(registry, "verification_registry_rows", rows)
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    first = calls["rows"]
    at.run()
    assert calls["rows"] == first
    resources["host_ram_available_gib"] = 3.99
    at.run()
    assert calls["rows"] == first + 1
    assert not at.exception, [e.value for e in at.exception]


def test_valid_self_verification_does_not_need_a_separate_verifier(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    st.cache_data.clear()
    monkeypatch.setattr(registry, "registry_model_status", lambda key, **kwargs: {
        "registry_key": key, "display_name": key, "model_id": key,
        "supported_for_verification": True, "supports_image_input": True,
        "runnable_for_generation": True, "readiness_status": "Ready",
        "readiness_reason": "mock ready", "resource_requirements": {}})
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [])
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    next(w for w in at.sidebar.radio if w.label == "Backend").set_value("Demo (scripted test doubles)").run()
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    assert next(w for w in at.sidebar.radio if w.label == "Verification strategy").value == "self"
    assert not next(b for b in at.button if b.label == "Analyse").disabled
    assert not at.exception, [e.value for e in at.exception]


def test_multiple_readiness_blockers_are_explained_once_near_analyse(monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    st.cache_data.clear()
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: {
        "host_ram_available_gib": 3.25, "gpu_available": True,
        "gpu_vram_free_gib": 6.0, "gpu_vram_total_gib": 8.0,
        "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None})
    monkeypatch.setattr(llama_backend, "_listener_process_info", lambda port: {})
    def blocked_status(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "supported_for_verification": True,
                "supports_image_input": True, "installed": True, "compatible": False,
                "runnable_for_generation": False, "readiness_status": "CUDA attestation incomplete",
                "readiness_reason": "launcher attestation is missing; current RAM of 3.25 GiB passes the configured 3.0 GiB floor",
                "backend_name": "llama.cpp local", "server_runtime_status": "Attestation missing or invalid",
                "server_runtime_reason": "no launcher runtime sidecar matches current listener",
                "endpoint_health_status": "Healthy; expected alias served", "server_pid": 24680,
                "server_process_identity": {"executable_path": "llama-server.exe"},
                "projector_integrity_status": "Verified", "projector_integrity": {"reason": "hash matched"},
                "hardware_readiness": "Ready", "resource_requirements": {"minimum_available_ram_gib": 3.0}}
    monkeypatch.setattr(registry, "registry_model_status", blocked_status)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [])
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.session_state["vu_analysis_mode"] = "official_research"
    at.run()
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    analyse = next(b for b in at.button if b.label == "Analyse")
    assert analyse.disabled
    errors = [element.value for element in at.error if "Analysis unavailable:" in element.value]
    assert len(errors) == 1
    assert "3.25 GiB" in errors[0]
    assert "attestation" in errors[0].lower()
    assert "Analysis unavailable:" not in "\n".join(element.value for element in at.error if "Analysis unavailable:" not in element.value)
    readiness = next(element for element in at.subheader if element.value == "Analysis readiness")
    assert readiness is not None
    readiness_df = next(element.value for element in at.dataframe if "Check" in element.value.columns)
    readiness_rows = {row["Check"]: row for _, row in readiness_df.iterrows()}
    assert {"Generation model", "Inference server", "Multimodal projector", "CUDA runtime attestation",
            "RAM and VRAM", "Verification strategy", "Verification model", "Uploaded image"} <= set(readiness_rows)
    assert readiness_rows["Inference server"]["Status"] == "Healthy; expected alias served"
    assert readiness_rows["CUDA runtime attestation"]["Status"] == "Attestation missing or invalid"
    assert readiness_rows["RAM and VRAM"]["Status"] == "Ready"
    assert readiness_rows["Generation model"]["Status"] == "CUDA attestation incomplete"
    assert "launcher attestation is missing" in readiness_rows["Generation model"]["Details"]
    assert readiness_rows["Verification model"]["Status"] == "Blocked"
    assert readiness_rows["Verification strategy"]["Status"] == "Ready"
    assert readiness_rows["Toolbox"]["Status"] == "Not attempted"
    assert readiness_rows["Uploaded image"]["Status"] == "Ready"
    assert not any("Analysis is ready" in item.value for item in at.success)
    assert not at.exception, [e.value for e in at.exception]


def test_no_image_readiness_renders_when_server_metadata_is_null(monkeypatch):
    import src.model_registry as registry
    import src.llama_cpp_backend as llama_backend
    import streamlit as st

    st.cache_data.clear()
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: {
        "host_ram_available_gib": 5.0, "gpu_available": True,
        "gpu_vram_free_gib": 6.0, "gpu_vram_total_gib": 8.0,
        "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None})
    monkeypatch.setattr(llama_backend, "_listener_process_info", lambda port: {})

    def status_with_missing_metadata(key, **kwargs):
        spec = registry.CATALOG[key]
        return {"registry_key": key, "display_name": spec.display_name or key,
                "model_id": spec.model_id, "supported_for_verification": True,
                "supports_image_input": True, "installed": True, "compatible": False,
                "runnable_for_generation": False, "readiness_status": "Runtime not ready",
                "readiness_reason": "Server metadata has not been recorded.",
                "backend_name": "llama.cpp local", "server_runtime_status": "Not available",
                "endpoint_health_status": "Unavailable", "server_pid": None,
                "server_process_identity": None, "projector_integrity": None,
                "projector_integrity_status": "Unknown", "hardware_readiness": "Ready",
                "resource_requirements": {"minimum_available_ram_gib": 4.0}}

    monkeypatch.setattr(registry, "registry_model_status", status_with_missing_metadata)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **kwargs: [])
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.session_state["vu_analysis_mode"] = "official_research"
    at.run()

    assert not at.exception, [error.value for error in at.exception]
    assert any("Upload an image to begin." in item.value for item in at.info)
    readiness_df = next(element.value for element in at.dataframe if "Check" in element.value.columns)
    readiness_rows = {row["Check"]: row for _, row in readiness_df.iterrows()}
    assert readiness_rows["Inference server"]["Status"] == "Unavailable"
    assert "executable identity unknown" in readiness_rows["Inference server"]["Details"]
    assert readiness_rows["Multimodal projector"]["Status"] == "Unknown"


def test_analyse_is_enabled_when_readiness_and_toolbox_mock_gates_pass(tmp_path, monkeypatch):
    at, _, _ = _configured_gguf_app(tmp_path, monkeypatch)
    next(b for b in at.button if b.label == "Use a sample image").click().run()
    analyse = next(b for b in at.button if b.label == "Analyse")
    assert not analyse.disabled
    assert any(element.value == "Analysis readiness" for element in at.subheader)
    assert not any("Analysis unavailable:" in element.value for element in at.error)
    assert not at.exception, [e.value for e in at.exception]


def test_visual_understanding_reports_oversized_raster(monkeypatch):
    from src import image_enhancement
    monkeypatch.setattr(image_enhancement, "MAX_IMAGE_PIXELS", 100)
    image_bytes = io.BytesIO()
    Image.new("RGB", (11, 10), color=(1, 2, 3)).save(image_bytes, format="PNG")
    at = _demo()
    at.file_uploader[0].upload("large.png", image_bytes.getvalue(), "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("pixel safety limit" in e.value for e in at.error)


def _configured_gguf_app(tmp_path, monkeypatch, *, startup=None, external_listener=None):
    import streamlit as st
    import src.llama_cpp_backend as llama_backend
    from src.llama_cpp_backend import LlamaCppServer, _SERVER_POOL, _UI_LEASES
    from src.model_registry import ToolboxReport
    from src.ui_helpers import demo_toolbox
    from src.usage import UsageTracker

    _SERVER_POOL.clear()
    _UI_LEASES.clear()
    st.cache_data.clear()
    exe = tmp_path / "llama-server.exe"
    model_dir = tmp_path / "gguf"
    model_dir.mkdir()
    exe.write_bytes(b"fake executable for mocked AppTest lifecycle")
    (model_dir / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf").write_bytes(b"GGUF" + b"x" * 1_000_001)
    (model_dir / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf").write_bytes(b"GGUF" + b"x" * 1_000_001)
    monkeypatch.setenv("EAIC_LLAMA_SERVER", str(exe))
    monkeypatch.setenv("EAIC_GGUF_DIR", str(model_dir))
    monkeypatch.setenv("EAIC_MODE", "local")
    # These tests exercise mocked lifecycle behavior. Keep the UI resource and
    # listener inputs isolated from the machine running pytest, including a
    # real externally managed server that may be listening on port 8091.
    monkeypatch.setattr(llama_backend, "local_resource_snapshot", lambda: {
        "host_ram_available_gib": 5.0, "gpu_available": True,
        "gpu_vram_free_gib": 5.0, "gpu_vram_total_gib": 8.0,
        "torch_cuda_allocated_gib": None, "torch_cuda_reserved_gib": None})
    def listener_info(port):
        for candidate in _SERVER_POOL.values():
            process = candidate.process
            if candidate.port == port and process is not None and process.poll() is None:
                identity = candidate.process_identity or {}
                return {"pid": identity.get("pid"), "executable_path": identity.get("executable_path"),
                        "process_create_time_epoch": identity.get("process_create_time_epoch"),
                        "cmdline": None, "host": "127.0.0.1", "port": int(port),
                        "listening": True, "rss_gib": None, "gpu_memory_mib": None,
                        "inspection_status": "available", "inspection_reason": ""}
        if external_listener is not None:
            return dict(external_listener)
        return {"pid": None, "executable_path": None, "process_create_time_epoch": None,
                "cmdline": None, "host": "127.0.0.1", "port": int(port),
                "listening": False, "rss_gib": None, "gpu_memory_mib": None,
                "inspection_status": "available", "inspection_reason": ""}
    monkeypatch.setattr(llama_backend, "_listener_process_info", listener_info)

    # The fixture uses temporary GGUF files and a mocked server/toolbox. Keep
    # these UI lifecycle tests independent of the host machine's live RAM/VRAM
    # snapshot while preserving the production resource gate.
    import src.model_registry as model_registry
    def mocked_model_status(key, *, cfg=None, generator_key=None, resource_snapshot=None):
        spec = (cfg.spec(key) if cfg is not None else model_registry.CATALOG[key])
        return {
            "registry_key": key, "display_name": spec.display_name or key,
            "model_id": spec.model_id, "revision": spec.revision,
            "family": spec.family, "architecture": spec.architecture,
            "parameter_size": spec.parameter_size, "quantization": "Q4_K_M",
            "supported_backend": "llama.cpp local", "supports_image_input": True,
            "supported_for_generation": spec.generation_supported,
            "supported_for_verification": spec.verification_supported,
            "runnable_for_generation": True,
            "installed": True, "compatible": True,
            "installation_status": "temporary test artifacts present",
            "compatibility_status": "mocked-compatible",
            "selectable_for_verification": bool(spec.kind == "hf_local" and spec.verification_supported and spec.supports_image_input),
            "readiness_status": "Ready", "readiness_reason": "mocked ready",
            "hardware_readiness": "Ready", "verification_adapter_status": "Compatible",
            "backend_name": "llama.cpp local", "availability": "Selectable",
            "model_integrity": {"ready": True, "status": "Verified", "reason": "mocked model hash matched"},
            "projector_integrity": {"ready": True, "status": "Verified", "reason": "mocked projector hash matched"},
            "server_runtime_ready": True, "server_runtime_status": "Ready",
            "server_runtime_reason": "mocked CUDA and projector attestation passed",
            "server_pid": None, "server_process_identity": {}, "attestation_path": None,
            "resource_requirements": {"test_double": True, "minimum_available_ram_gib": 3.0,
                                      "required_free_vram_gib": 2.0}, "reason": "",
        }
    monkeypatch.setattr(model_registry, "registry_model_status", mocked_model_status)

    def build_mock_toolbox(cfg):
        toolbox = demo_toolbox(UsageTracker())
        if cfg.verification_strategy == "self":
            toolbox.verifier = toolbox.generator
            toolbox.verification_strategy = "self"
            toolbox.verification_prompt_version = cfg.verification_prompt_version
        return toolbox, ToolboxReport(cfg.mode)
    monkeypatch.setattr("src.model_registry.build_toolbox", build_mock_toolbox)

    calls = {"start": 0}
    def fake_start(server):
        calls["start"] += 1
        if startup:
            startup(server, calls["start"])
            return
        server.process = Mock()
        server.process.pid = 49123
        server.process.poll.return_value = None
        server.process_identity = {"pid": 49123, "executable_path": str(server.executable.resolve()),
                                   "process_create_time_epoch": 1700000000.0}
    monkeypatch.setattr(LlamaCppServer, "start", fake_start)

    # These lifecycle controls now belong to the explicit research workflow;
    # Standard is a separate CPU-only application mode.
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.session_state["vu_analysis_mode"] = "official_research"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at, calls, _SERVER_POOL


def _click(at, label):
    button = next(b for b in at.button if b.label == label)
    if button.disabled:
        errors = [element.value for element in at.error]
        raise AssertionError(f"{label!r} is disabled; current validation errors: {errors}")
    button.click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_test_gguf_session_lease_rerun_upload_analysis_handoff_and_stop(tmp_path, monkeypatch):
    at, calls, pool = _configured_gguf_app(tmp_path, monkeypatch)
    server = next(iter(pool.values()))
    _click(at, "Start selected local GGUF model")
    assert calls["start"] == 1 and server.status()["leases"] == 1 and server.status()["running"]
    # A normal page rerun and image selection preserve one UI lease.
    at.run()
    assert server.status()["leases"] == 1
    image_bytes = io.BytesIO()
    Image.new("RGB", (24, 16), color=(120, 80, 40)).save(image_bytes, format="PNG")
    at.file_uploader[0].upload("lifecycle.png", image_bytes.getvalue(), "image/png").run()
    assert server.status()["leases"] == 1
    _click(at, "Analyse")
    assert server.status()["leases"] == 0 and not server.status()["running"]
    assert any("SIMULATED" in w.value for w in at.warning)


def test_app_test_explicit_stop_releases_ui_lease(tmp_path, monkeypatch):
    at, _, pool = _configured_gguf_app(tmp_path, monkeypatch)
    server = next(iter(pool.values()))
    _click(at, "Start selected local GGUF model")
    assert server.status()["leases"] == 1
    _click(at, "Stop local GGUF model")
    assert server.status()["leases"] == 0 and not server.status()["running"]


def test_external_server_disables_both_controls_with_manual_shutdown_guidance(tmp_path, monkeypatch):
    external = {"pid": 9712, "executable_path": r"C:\AI\llama-server.exe",
                "process_create_time_epoch": 1760000000.25, "cmdline": None,
                "host": "127.0.0.1", "port": 8091, "listening": True,
                "rss_gib": None, "gpu_memory_mib": None,
                "inspection_status": "available", "inspection_reason": ""}
    at, calls, pool = _configured_gguf_app(tmp_path, monkeypatch, external_listener=external)
    assert not at.exception, [item.value for item in at.exception]
    start = next(button for button in at.button if button.label == "Start selected local GGUF model")
    stop = next(button for button in at.button if button.label == "Stop local GGUF model")
    assert start.disabled and stop.disabled
    assert "port 8091 is occupied" in " ".join(item.value for item in at.caption).lower()
    assert "outside the current application session" in " ".join(item.value for item in at.caption).lower()
    readiness = next(element.value for element in at.dataframe if "Check" in element.value.columns
                     and "Lifecycle state" in set(element.value["Check"]))
    rows = {row["Check"]: row for _, row in readiness.iterrows()}
    assert rows["Lifecycle state"]["Status"] == "RUNNING_EXTERNAL"
    identity_panel = next(element for element in at.expander if "Verified process identity" in element.label)
    assert identity_panel is not None
    assert calls["start"] == 0 and not next(iter(pool.values())).status()["running"]


def test_unknown_listener_identity_never_enables_start_or_stop(tmp_path, monkeypatch):
    unknown = {"pid": None, "executable_path": None, "process_create_time_epoch": None,
               "cmdline": None, "host": "127.0.0.1", "port": 8091, "listening": True,
               "rss_gib": None, "gpu_memory_mib": None,
               "inspection_status": "available", "inspection_reason": ""}
    at, calls, _ = _configured_gguf_app(tmp_path, monkeypatch, external_listener=unknown)
    assert not at.exception, [item.value for item in at.exception]
    assert next(button for button in at.button if button.label == "Start selected local GGUF model").disabled
    assert next(button for button in at.button if button.label == "Stop local GGUF model").disabled
    assert "identity is incomplete" in " ".join(item.value for item in at.caption).lower()
    assert calls["start"] == 0


def test_process_from_prior_session_is_not_automatically_owned(tmp_path, monkeypatch):
    at, _, pool = _configured_gguf_app(tmp_path, monkeypatch)
    server = next(iter(pool.values()))
    server.process = Mock()
    server.process.pid = 49125
    server.process.poll.return_value = None
    server.process_identity = {"pid": 49125, "executable_path": str(server.executable.resolve()),
                               "process_create_time_epoch": 1700000002.0}
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    assert next(button for button in at.button if button.label == "Start selected local GGUF model").disabled
    assert next(button for button in at.button if button.label == "Stop local GGUF model").disabled
    assert "outside the current application session" in " ".join(item.value for item in at.caption).lower()


def test_stale_starting_state_is_cleared_when_model_profile_changes(tmp_path, monkeypatch):
    at, _, _ = _configured_gguf_app(tmp_path, monkeypatch)
    at.session_state["vu_gguf_server_action"] = "starting"
    at.session_state["vu_gguf_last_start_error"] = "old failure"
    next(widget for widget in at.sidebar.radio if widget.label == "Analysis mode").set_value("standard").run()
    assert not at.exception, [item.value for item in at.exception]
    assert "vu_gguf_server_action" not in at.session_state
    assert "vu_gguf_last_start_error" not in at.session_state


def test_toolbox_exception_is_structured_and_redacts_local_paths(tmp_path, monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    at, _, _ = _configured_gguf_app(tmp_path, monkeypatch)
    next(button for button in at.button if button.label == "Use a sample image").click().run()
    monkeypatch.setattr(registry, "build_toolbox",
                        Mock(side_effect=RuntimeError(r"adapter failed at C:\private\model\weights.bin")))
    st.cache_data.clear()
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    assert next(button for button in at.button if button.label == "Analyse").disabled
    errors = [item.value for item in at.error if "Analysis unavailable:" in item.value]
    assert len(errors) == 1
    assert "toolbox construction failed (runtimeerror)" in errors[0].lower()
    assert "C:\\private\\model" not in errors[0]
    readiness = next(element.value for element in at.dataframe
                     if "Check" in element.value.columns and "Analysis" in set(element.value["Check"]))
    rows = {row["Check"]: row for _, row in readiness.iterrows()}
    assert rows["Toolbox"]["Status"] == "Construction failed"
    assert "detailed diagnostics were written" in rows["Toolbox"]["Details"]


def test_ready_smollm_verifier_is_distinguished_from_blocked_generation_runtime(tmp_path, monkeypatch):
    import streamlit as st
    import src.model_registry as registry
    at, _, _ = _configured_gguf_app(tmp_path, monkeypatch)
    base_status = registry.registry_model_status
    def blocked_generator(key, **kwargs):
        row = base_status(key, **kwargs)
        if key == "gguf-qwen2.5-vl-3b":
            row.update(runnable_for_generation=False, compatible=False,
                       readiness_status="Attestation missing or invalid",
                       readiness_reason=("RuntimeError: CUDA runtime gate refused execution: legacy or unsupported "
                                         "sidecar schema lacks version-3 runtime provenance"),
                       backend_name="llama.cpp local",
                       server_runtime_ready=False, server_runtime_status="Attestation missing or invalid",
                       server_runtime_reason="legacy sidecar schema 2 lacks schema-3 CUDA and projector placement evidence")
        return row
    calls = {"build": 0}
    monkeypatch.setattr(registry, "registry_model_status", blocked_generator)
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **_kwargs: [{
        "registry_key": "smolvlm", "model_id": registry.CATALOG["smolvlm"].model_id,
        "display_name": "SmolVLM-Instruct", "family": "smolvlm", "supported_backend": "Transformers local",
        "installed": True, "local_installation_status": "Installed", "supports_image_input": True,
        "verification_adapter_status": "Compatible", "hardware_readiness": "Ready",
        "selectable_for_verification": True, "readiness_status": "Ready",
        "readiness_reason": "mocked installed CPU-compatible verifier"}])
    monkeypatch.setattr(registry, "build_toolbox", lambda cfg: calls.update(build=calls["build"] + 1))
    st.cache_data.clear()
    strategy = next(widget for widget in at.sidebar.radio if widget.label == "Verification strategy")
    strategy.set_value("cross_model").run()
    verifier = next(widget for widget in at.sidebar.selectbox if widget.label == "Verification model")
    verifier.set_value("smolvlm").run()
    _click(at, "Use a sample image")
    assert not at.exception, [item.value for item in at.exception]
    assert at.session_state["vu_verification_selected_model_id"] == "smolvlm"
    readiness = [element.value for element in at.dataframe if "Check" in element.value.columns]
    analysis = next(frame for frame in readiness if "Analysis" in set(frame["Check"]))
    rows = {row["Check"]: row for _, row in analysis.iterrows()}
    assert rows["Generation model"]["Status"] == "Attestation missing or invalid"
    assert rows["Verification model"]["Status"] == "Ready"
    assert rows["Verification strategy"]["Status"] == "Ready"
    assert rows["Toolbox"]["Status"] == "Not attempted"
    assert "not attempted" in str(rows["Toolbox"]["Details"]).lower()
    assert "see the generation model and cuda runtime attestation rows" in str(rows["Toolbox"]["Details"]).lower()
    analysis_errors = [item.value for item in at.error if "Analysis unavailable:" in item.value]
    assert len(analysis_errors) == 1
    assert analysis_errors[0].count("legacy or unsupported sidecar schema lacks version-3 runtime provenance") == 1
    assert "Toolbox next action: RuntimeError" not in analysis_errors[0]
    assert any("legacy sidecar cannot be upgraded by editing JSON" in item.value for item in at.info)
    assert next(button for button in at.button if button.label == "Analyse").disabled
    assert calls["build"] == 0


@pytest.mark.parametrize("selection", ["transformer", "baseline", "demo"])
def test_app_test_model_and_backend_switches_release_gguf_session_lease(tmp_path, monkeypatch, selection):
    at, _, pool = _configured_gguf_app(tmp_path, monkeypatch)
    server = next(iter(pool.values()))
    _click(at, "Start selected local GGUF model")
    assert server.status()["leases"] == 1
    if selection == "transformer":
        next(w for w in at.sidebar.radio if w.label == "Analysis mode").set_value("standard").run()
    elif selection == "baseline":
        next(w for w in at.sidebar.radio if w.label == "Analysis mode").set_value("standard").run()
    else:
        next(w for w in at.sidebar.radio if w.label == "Backend").set_value("Demo (scripted test doubles)").run()
    assert not at.exception, [e.value for e in at.exception]
    assert server.status()["leases"] == 0 and not server.status()["running"]


def test_app_test_failed_start_releases_lease_and_retry_then_succeeds(tmp_path, monkeypatch):
    def fail_first(server, attempt):
        if attempt == 1:
            raise RuntimeError("mock startup failure; log: results/llama_logs/mock.log")
        server.process = Mock()
        server.process.pid = 49124
        server.process.poll.return_value = None
        server.process_identity = {"pid": 49124, "executable_path": str(server.executable.resolve()),
                                   "process_create_time_epoch": 1700000001.0}
    at, calls, pool = _configured_gguf_app(tmp_path, monkeypatch, startup=fail_first)
    server = next(iter(pool.values()))
    _click(at, "Start selected local GGUF model")
    assert server.status()["leases"] == 0 and not server.status()["running"]
    assert any("mock startup failure" in e.value for e in at.error)
    at.run()  # clear the previous AppTest button event before the explicit retry
    _click(at, "Start selected local GGUF model")
    assert calls["start"] == 2 and server.status()["leases"] == 1 and server.status()["running"], (
        calls, server.status(), [e.value for e in at.error],
        [c.value for c in at.caption], at.session_state.get("vu_gguf_server_action"))
    _click(at, "Stop local GGUF model")
    assert server.status()["leases"] == 0 and not server.status()["running"]


def test_app_test_analysis_failure_releases_session_lease(tmp_path, monkeypatch):
    at, _, pool = _configured_gguf_app(tmp_path, monkeypatch)
    server = next(iter(pool.values()))
    _click(at, "Start selected local GGUF model")
    _click(at, "Use a sample image")
    monkeypatch.setattr("src.understanding_pipeline.UnderstandingPipeline.run", Mock(side_effect=RuntimeError("mock analysis failure")))
    _click(at, "Analyse")
    assert server.status()["leases"] == 0 and not server.status()["running"]
    assert any("mock analysis failure" in e.value for e in at.error)


@pytest.mark.parametrize("analysis_mode", ["engineering_preview", "official_research"])
def test_phase25_modes_are_isolated_to_app_port_and_block_without_current_evidence(monkeypatch, analysis_mode):
    """Exercise the actual page in app mode while forbidding any inspection of external port 8091."""
    import src.llama_cpp_backend as llama_backend
    observed = []
    original = llama_backend._listener_process_info

    def app_port_only(port):
        observed.append(port)
        assert port == 8093, "Phase 25 must never inspect or touch the externally owned 8091 server"
        return original(port)

    monkeypatch.setattr(llama_backend, "_listener_process_info", app_port_only)
    at = AppTest.from_file(PAGE, default_timeout=180)
    at.session_state["vu_analysis_mode"] = analysis_mode
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    load_label = "Load pinned engineering image" if analysis_mode == "engineering_preview" else "Use a sample image"
    next(button for button in at.button if button.label == load_label).click().run()
    assert not at.exception, [item.value for item in at.exception]
    assert observed and set(observed) == {8093}
    model = next(widget for widget in at.sidebar.selectbox if widget.label == "Local vision-language model")
    assert model.value == "gguf-qwen2.5-vl-3b" and model.disabled
    assert not any(button.label in {"Analyse", "Run Engineering Preview"} and not button.disabled
                   for button in at.button)
    if analysis_mode == "engineering_preview":
        consent = next(widget for widget in at.sidebar.checkbox
                       if widget.label.startswith("I explicitly authorize one real"))
        assert consent.value is False
        uploader = next(widget for widget in at.file_uploader if widget.label == "Upload an image")
        assert uploader.disabled
    else:
        errors = " ".join(str(item.value).lower() for item in at.error)
        assert "runtime" in errors and "approval" in errors


def test_engineering_preview_mocked_pipeline_keeps_result_session_only(monkeypatch):
    """Exercise the Preview UI with scripted doubles; this is not runtime evidence."""
    import streamlit as st
    import src.llama_cpp_backend as llama_backend
    import src.model_registry as registry
    from src.ui_helpers import demo_toolbox
    from src.usage import UsageTracker

    st.cache_data.clear()
    monkeypatch.setattr(llama_backend, "_listener_process_info", lambda port: {
        "host": "127.0.0.1", "port": port, "listening": False, "pid": None,
        "inspection_status": "available", "inspection_reason": "", "identity_ambiguous": False})
    monkeypatch.setattr(registry, "registry_model_status", lambda *_args, **_kwargs: {
        "registry_key": "gguf-qwen2.5-vl-3b", "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
        "display_name": "Qwen2.5-VL-3B", "backend_name": "llama.cpp local",
        "readiness_status": "Ready", "readiness_reason": "mocked runtime pass",
        "reason": "", "runnable_for_generation": True, "installed": True, "compatible": True,
        "supported_for_verification": True, "server_running": True,
        "server_runtime_ready": True, "server_runtime_status": "Ready", "server_runtime_reason": "mocked v1 gate",
        "endpoint_health_status": "Healthy; expected alias served", "server_process_identity": {},
        "model_integrity": {"ready": True, "status": "Verified", "reason": "mock"},
        "projector_integrity": {"ready": True, "status": "Verified", "reason": "mock"},
        "projector_integrity_status": "Verified", "installation_status": "present"})
    monkeypatch.setattr(registry, "verification_registry_rows", lambda **_kwargs: [])
    def scripted_toolbox(cfg):
        toolbox = demo_toolbox(UsageTracker())
        toolbox.verifier = toolbox.generator
        toolbox.verification_strategy = "self"
        toolbox.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
        return toolbox, None
    monkeypatch.setattr(registry, "build_toolbox", scripted_toolbox)
    monkeypatch.setattr(registry, "_cached_hf_snapshot", lambda *_args, **_kwargs: (False, "not installed", "mocked offline"))

    at = AppTest.from_file(PAGE, default_timeout=180)
    at.session_state["vu_analysis_mode"] = "engineering_preview"
    at.session_state["vu_preview_consent"] = True
    at.run()
    assert not at.exception, [item.value for item in at.exception]
    next(button for button in at.button if button.label == "Load pinned engineering image").click().run()
    assert not at.exception, [item.value for item in at.exception]
    run_button = next(button for button in at.button if button.label == "Run Engineering Preview")
    assert run_button.disabled is False, [item.value for item in at.error]
    run_button.click().run()
    assert not at.exception, [item.value for item in at.exception]
    assert "vu_preview_result" in at.session_state
    assert "vu_result" not in at.session_state
    assert at.session_state["vu_preview_result"][1].simulated is True
    assert at.session_state["vu_preview_authorization_consumed"] is True
    assert any("ENGINEERING PREVIEW RESULT" in item.value for item in at.warning)
    at.run()
    assert next(widget for widget in at.sidebar.checkbox
                if widget.label.startswith("I explicitly authorize one real")).value is False
    assert next(button for button in at.button if button.label == "Run Engineering Preview").disabled is True
    assert not at.exception, [item.value for item in at.exception]

def test_standard_cpu_self_exposes_persisted_lightweight_and_full_profiles():
    at = AppTest.from_file(PAGE, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    selector = next(w for w in at.sidebar.selectbox if w.label == "Standard CPU development path")
    assert selector.value == "qwen_only_lightweight"
    selector.set_value("full_evidence_enabled").run()
    assert not at.exception, [e.value for e in at.exception]
    selector = next(w for w in at.sidebar.selectbox if w.label == "Standard CPU development path")
    assert selector.value == "full_evidence_enabled"

