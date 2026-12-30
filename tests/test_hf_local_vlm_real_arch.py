"""HFLocalVLM on a REAL transformers architecture (Qwen2.5-VL) with a tiny RANDOM-WEIGHT checkpoint built on the fly.

What this proves: the loader class resolution, processor/chat-template input route, pixel budget, generate/decode path, strict
quantization behaviour and unload work against the installed transformers. What it does NOT prove: that any pretrained model
produces good captions (the output text here is meaningless by construction). Real-weight inference is checked only by
``scripts/smoke_test_local.py`` on the user's machine (marker ``needs_weights``).
"""
import gc

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")

from src.gpu_memory import QuantizationUnavailable  # noqa: E402
from src.vision_models import HFLocalVLM  # noqa: E402
from tests.support.tiny_vlm import build_tiny_qwen25vl  # noqa: E402


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny") / "qwen25vl-tiny-random"
    build_tiny_qwen25vl(d)
    return str(d)


def _img(w=64, h=96, seed=0):
    return Image.fromarray((np.random.default_rng(seed).random((h, w, 3)) * 255).astype("uint8"))


def _vlm(path, **kw):
    kw.setdefault("device", "cpu")
    kw.setdefault("dtype", "fp32")
    kw.setdefault("cache_dir", None)
    return HFLocalVLM(path, **kw)


def test_loads_with_official_class_and_route(tiny_dir):
    m = _vlm(tiny_dir, revision="main")
    r = m.generate([_img()], "Describe this image.", max_tokens=5)
    assert isinstance(r.text, str)
    assert r.output_tokens <= 5 and r.input_tokens > 0
    li = m.load_info
    assert li["model_class"] in HFLocalVLM.MODEL_CLASS_ORDER
    assert li["revision_requested"] == "main" and li["revision_resolved"] == li["revision"]
    assert li["class"] == "Qwen2_5_VLForConditionalGeneration"
    assert li["input_route"] == "template-text + processor(images=)"
    assert li["quantization_effective"] is None and li["device"] == "cpu"
    assert li["loading_flags"] == {"use_safetensors": True, "weights_only": True,
                                   "low_cpu_mem_usage": True, "disable_mmap": False}
    assert m.load_status == "loaded"


def test_pixel_budget_caps_image_tokens(tiny_dir):
    big = _img(448, 448)
    small_budget = _vlm(tiny_dir, min_pixels=28 * 28 * 4, max_pixels=28 * 28 * 16)
    large_budget = _vlm(tiny_dir, min_pixels=28 * 28 * 4, max_pixels=28 * 28 * 64)
    a = small_budget.generate([big], "x", max_tokens=1).input_tokens
    b = large_budget.generate([big], "x", max_tokens=1).input_tokens
    assert a < b


def test_same_pixel_count_same_token_count(tiny_dir):
    m = _vlm(tiny_dir, max_pixels=28 * 28 * 64)
    wide = m.generate([_img(224, 56)], "x", max_tokens=1).input_tokens
    tall = m.generate([_img(56, 224)], "x", max_tokens=1).input_tokens
    assert wide == tall
    assert m.generate([_img(224, 224)], "x", max_tokens=1).input_tokens > wide


def test_quantization_unavailable_is_an_error_not_a_fallback(tiny_dir):
    m = _vlm(tiny_dir, quantization="4bit")               # CPU: bitsandbytes cannot serve this request
    with pytest.raises(QuantizationUnavailable) as e:
        m.generate([_img()], "x", max_tokens=2)
    assert "4bit" in str(e.value) and "full-precision" in str(e.value)
    assert m._model is None                               # nothing loaded


def test_explicit_optional_quantization_records_the_fallback(tiny_dir):
    m = _vlm(tiny_dir, quantization="4bit", require_quantization=False)
    m.generate([_img()], "x", max_tokens=2)
    assert m.load_info["quantization_requested"] == "4bit"
    assert m.load_info["quantization_effective"] is None
    assert "UNQUANTIZED" in m.load_info["quant_note"]


def test_unload_drops_model_and_processor_and_allows_reload(tiny_dir):
    m = _vlm(tiny_dir)
    m.generate([_img()], "x", max_tokens=1)
    assert m._model is not None
    m.unload()
    assert m._model is None and m._processor is None
    gc.collect()
    m.generate([_img()], "x", max_tokens=1)                # reloads cleanly
    assert m._model is not None


def test_missing_weights_raise_unavailable_with_guidance(tmp_path):
    from src.vision_types import VLMUnavailable
    m = _vlm(str(tmp_path / "does-not-exist"))
    with pytest.raises(VLMUnavailable) as e:
        m.generate([_img()], "x", max_tokens=1)
    assert "weights" in str(e.value).lower()
    assert m.load_status == "load_failed"


def test_estimate_and_device_hint():
    m = _vlm("Qwen/Qwen2.5-VL-3B-Instruct", dtype="bf16", device="cuda")
    assert m.estimate_vram_gb() > 6.0 and m.device_hint == "cuda"
    q = _vlm("Qwen/Qwen2.5-VL-3B-Instruct", quantization="4bit", device="cuda")
    assert q.estimate_vram_gb() < 4.5
    q.device_hint = "cpu"
    assert q.device_hint == "cpu"


def test_nf4_configuration_is_explicit_and_architecture_checked():
    pytest.importorskip("bitsandbytes")
    pytest.importorskip("accelerate")
    from src.gpu_memory import QuantizationUnavailable

    q = HFLocalVLM("Qwen/Qwen2.5-VL-3B-Instruct", quantization="4bit", device="cuda")
    cfg = q._quant_config(torch, "qwen2_5_vl")
    assert cfg is not None
    assert cfg.bnb_4bit_quant_type == "nf4"
    assert cfg.bnb_4bit_use_double_quant is True
    assert str(cfg.bnb_4bit_compute_dtype).replace("torch.", "") in {"bfloat16", "float16"}
    with pytest.raises(QuantizationUnavailable, match="not in the tested"):
        q._quant_config(torch, "unknown_architecture")
