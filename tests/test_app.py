"""Headless smoke test of the Streamlit interface (demo/stub backend, no models needed)."""
from __future__ import annotations

import ast
import io
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app(monkeypatch) -> AppTest:
    monkeypatch.setenv("EAIC_BACKEND", "stub")
    return AppTest.from_file(APP, default_timeout=120)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_initial_page_prompts_for_an_image(monkeypatch):
    at = _app(monkeypatch).run()
    assert at.file_uploader[0].proto.max_upload_size_mb == 50
    assert not at.exception
    assert any("Upload an image" in i.value for i in at.info)
    assert any("Demo mode" in w.value for w in at.warning)  # stub is clearly labelled


def test_legacy_uploader_has_50_mib_limit_and_corrupt_upload_is_reported(monkeypatch):
    tree = ast.parse(Path(APP).read_text(encoding="utf-8"))
    upload_calls = [node for node in ast.walk(tree)
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "file_uploader"]
    assert any(any(k.arg == "max_upload_size" and isinstance(k.value, ast.Constant)
                   and k.value.value == 50 for k in call.keywords) for call in upload_calls)

    at = _app(monkeypatch).run()
    valid = io.BytesIO()
    Image.new("RGB", (16, 16)).save(valid, format="PNG")
    at.file_uploader[0].upload("valid.png", valid.getvalue(), "image/png").run()
    _button(at, "Run analysis").click().run()
    assert "result" in at.session_state
    at.file_uploader[0].upload("corrupt.png", b"not an image", "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Could not read this image" in e.value for e in at.error)
    assert "result" not in at.session_state and "run_key" not in at.session_state


def test_legacy_app_valid_uploaded_image_runs_and_reruns(monkeypatch):
    encoded = io.BytesIO()
    Image.new("RGB", (32, 24), (80, 120, 160)).save(encoded, format="PNG")
    at = _app(monkeypatch).run()
    at.file_uploader[0].upload("scene.png", encoded.getvalue(), "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    _button(at, "Run analysis").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.success
    assert any("scene.png" in m.value for m in at.markdown)
    at.run()
    assert not at.exception and at.success


def test_legacy_sample_selection_survives_reruns_with_old_upload_widget_value(monkeypatch):
    encoded = io.BytesIO()
    Image.new("RGB", (32, 24), (250, 10, 10)).save(encoded, format="PNG")
    at = _app(monkeypatch).run()
    at.file_uploader[0].upload("uploaded.png", encoded.getvalue(), "image/png").run()
    _button(at, "Use a sample image").click().run()
    sample_bytes = at.session_state["image_bytes"]
    assert sample_bytes != encoded.getvalue()
    at.run()
    assert at.session_state["image_bytes"] == sample_bytes
    assert at.session_state["image_name"] == "sample"


def test_legacy_app_uploader_restricts_unsupported_extensions(monkeypatch):
    at = _app(monkeypatch).run()
    assert set(at.file_uploader[0].proto.type) == {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def test_legacy_app_reports_oversized_raster(monkeypatch):
    from src import image_enhancement
    monkeypatch.setattr(image_enhancement, "MAX_IMAGE_PIXELS", 100)
    encoded = io.BytesIO()
    Image.new("RGB", (11, 10)).save(encoded, format="PNG")
    at = _app(monkeypatch).run()
    at.file_uploader[0].upload("large.png", encoded.getvalue(), "image/png").run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("pixel safety limit" in e.value for e in at.error)


def test_legacy_app_analysis_failure_is_visible_and_does_not_keep_old_result(monkeypatch):
    monkeypatch.setattr("src.pipeline.CaptioningPipeline.run", Mock(side_effect=RuntimeError("scripted pipeline failure")))
    at = _app(monkeypatch).run()
    _button(at, "Use a sample image").click().run()
    _button(at, "Run analysis").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Processing failed: RuntimeError: scripted pipeline failure" in e.value for e in at.error)
    assert "result" not in at.session_state and "run_key" not in at.session_state


def test_full_flow_renders_every_section(monkeypatch):
    at = _app(monkeypatch).run()
    _button(at, "Use a sample image").click().run()
    _button(at, "Run analysis").click().run()
    assert not at.exception, [e.value for e in at.exception]
    headers = [h.value for h in at.header]
    for n in range(1, 7):
        assert any(h.startswith(f"{n}.") for h in headers), f"section {n} missing: {headers}"
    assert at.success, "selected caption not displayed"
    assert len(at.dataframe) >= 1
    assert any(b.label.startswith("Download full analysis") for b in at.get("download_button"))


def test_changing_selector_weights_rescoring_does_not_crash(monkeypatch):
    at = _app(monkeypatch).run()
    _button(at, "Use a sample image").click().run()
    _button(at, "Run analysis").click().run()
    margin = next(s for s in at.sidebar.slider if s.label == "Switch margin")
    margin.set_value(0.3).run()
    assert not at.exception
    assert at.success
