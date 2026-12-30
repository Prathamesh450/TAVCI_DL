"""OPT-IN tests with REAL pretrained weights. Skipped by default; run on a machine with a GPU and network:

    $env:EAIC_RUN_WEIGHT_TESTS = "1"        # PowerShell
    python -m pytest tests\\test_real_weights.py -v -s

They have NOT been run in the sandbox (no weights, no GPU). Passing means only: the model loaded, answered, and the answer was non-empty.
Whether the captions are *good* is judged by reading them (docs/BENCHMARK_RESULTS.md), not by these tests.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
pytestmark = [pytest.mark.needs_weights, pytest.mark.needs_gpu]


def test_primary_vlm_smoke_on_sample_image(tmp_path):
    out = tmp_path / "smoke.json"
    r = subprocess.run([sys.executable, "scripts/smoke_test_local.py", "--image", "assets/samples/synthetic_scene.png", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True, timeout=3600)
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert r.returncode == 0, rep.get("error") or r.stderr[-800:]
    assert rep["result_kind"] == "actual_inference" and rep["captions"]["concise"].strip()
    assert rep["memory"]["peak_vram_allocated_during_inference_gb"] < rep["memory"]["total_vram_gb"]
