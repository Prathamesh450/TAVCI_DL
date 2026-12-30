"""scripts/smoke_test_local.py: control flow, refusal paths and report schema. Uses ONLY a tiny random-weight model (plumbing); real-weight
runs are done by the user on their GPU (see docs/WINDOWS_SETUP.md)."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("torchvision")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("smoke_test_local", ROOT / "scripts" / "smoke_test_local.py")
smoke = importlib.util.module_from_spec(spec)
sys.modules["smoke_test_local"] = smoke
spec.loader.exec_module(smoke)

from tests.support.tiny_vlm import build_tiny_qwen25vl  # noqa: E402


@pytest.fixture(scope="module")
def tiny_dir(tmp_path_factory):
    return str(build_tiny_qwen25vl(tmp_path_factory.mktemp("t") / "tiny"))


def _run(tmp_path, *argv):
    out = tmp_path / "r.json"
    code = smoke.main([*argv, "--out", str(out)])
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_plumbing_estimate_does_not_parse_random_temporary_suffix_as_checkpoint_size():
    from src.gpu_memory import estimate_vram_gb, params_from_id
    random_temp_model_path = r"C:\Users\test\AppData\Local\Temp\eaic_tiny_84mtbc8b\tiny"
    assert params_from_id(random_temp_model_path) == 8.0  # the generic ID heuristic can see this suffix
    params_b = smoke._plumbing_test_params_b(None)
    assert params_b == 0.01
    assert estimate_vram_gb(params_b, "fp32") < 7.0  # the unchanged 7 GiB available budget still applies
    assert smoke._plumbing_test_params_b(0.02) == 0.02  # explicit override remains respected


def test_plumbing_selftest_is_labelled_and_complete(tmp_path):
    code, r = _run(tmp_path, "--plumbing-selftest", "--repeat", "1", "--caption-tokens", "4", "--detail-tokens", "6")
    assert code == 0 and r["status"] == "ok"
    assert r["result_kind"] == "plumbing_test_random_weights"           # never reported as actual inference
    for key in ("model_config", "environment", "load", "inference", "captions", "memory", "image", "command_line", "started_at"):
        assert key in r
    assert r["load"]["seconds"] >= 0 and r["load"]["info"]["class"] == "Qwen2_5_VLForConditionalGeneration"
    labels = [x["label"] for x in r["inference"]]
    assert labels[0] == "caption_first_call" and labels[-1] == "detailed_description"
    assert r["memory"]["ram_process_peak_gb"] is not None
    assert r["image"]["kind"].startswith("synthetic") and len(r["image"]["sha256"]) == 64


def test_real_model_name_without_cuda_is_refused_not_faked(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    code, r = _run(tmp_path, "--image", str(ROOT / "assets" / "samples" / "synthetic_scene.png"))
    assert code == 2 and r["status"] == "refused" and r["result_kind"] == "unavailable"
    assert "CUDA is not available" in r["error"]["message"]
    assert "captions" not in r                                           # nothing invented


def test_quantization_unavailable_is_refused(tmp_path, tiny_dir):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    code, r = _run(tmp_path, "--model", tiny_dir, "--quant", "4bit", "--allow-cpu", "--dtype", "fp32",
                   "--image", str(ROOT / "assets" / "samples" / "synthetic_scene.png"))
    assert code == 2 and r["status"] == "refused"
    assert r["error"]["type"] == "QuantizationUnavailable" and r["error"]["stage"] == "load"
    assert "captions" not in r


def test_missing_image_fails_cleanly(tmp_path, tiny_dir):
    code, r = _run(tmp_path, "--model", tiny_dir, "--quant", "none", "--allow-cpu", "--dtype", "fp32", "--image", str(tmp_path / "nope.jpg"))
    assert code == 1 and r["error"]["type"] == "FileNotFoundError"


def test_random_weight_dir_is_detected_even_without_selftest_flag(tmp_path, tiny_dir):
    code, r = _run(tmp_path, "--model", tiny_dir, "--quant", "none", "--allow-cpu", "--dtype", "fp32", "--repeat", "0",
                   "--caption-tokens", "3", "--detail-tokens", "3", "--image", str(ROOT / "assets" / "samples" / "synthetic_scene.png"))
    assert code == 0 and r["result_kind"] == "plumbing_test_random_weights"


def test_category_eval_runner_plumbing_on_tiny_model(tmp_path, tiny_dir):
    import numpy as np
    from PIL import Image
    spec2 = importlib.util.spec_from_file_location("run_category_eval", ROOT / "scripts" / "run_category_eval.py")
    mod = importlib.util.module_from_spec(spec2)
    sys.modules["run_category_eval"] = mod
    spec2.loader.exec_module(mod)
    for cat in ("anime", "screenshots"):
        d = tmp_path / "imgs" / cat
        d.mkdir(parents=True)
        Image.fromarray((np.random.default_rng(1).random((64, 64, 3)) * 255).astype("uint8")).save(d / "a.png")
        (d / "a.txt").write_text("a noise square", encoding="utf-8")
    code = mod.main(["--root", str(tmp_path / "imgs"), "--model", tiny_dir, "--quant", "none", "--dtype", "fp32", "--allow-cpu",
                     "--caption-tokens", "3", "--detail-tokens", "3", "--out-dir", str(tmp_path / "out"), "--run-name", "r"])
    assert code == 0
    meta = json.loads((tmp_path / "out" / "r" / "meta.json").read_text())
    assert meta["result_kind"] == "plumbing_test_random_weights"   # random-weight dir is never reported as actual inference
    rows = (tmp_path / "out" / "r" / "records.jsonl").read_text().splitlines()
    assert len(rows) == 2 and "| anime |" in (tmp_path / "out" / "r" / "review.md").read_text()


def test_category_eval_refuses_without_cuda_and_records_no_captions(tmp_path):
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    import numpy as np
    from PIL import Image
    spec2 = importlib.util.spec_from_file_location("run_category_eval2", ROOT / "scripts" / "run_category_eval.py")
    mod = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(mod)
    d = tmp_path / "imgs" / "anime"
    d.mkdir(parents=True)
    Image.fromarray(np.zeros((32, 32, 3), "uint8")).save(d / "a.png")
    code = mod.main(["--root", str(tmp_path / "imgs"), "--out-dir", str(tmp_path / "out"), "--run-name", "r"])
    meta = json.loads((tmp_path / "out" / "r" / "meta.json").read_text())
    assert code == 2 and meta["result_kind"] == "unavailable" and meta["n_images"] == 0
