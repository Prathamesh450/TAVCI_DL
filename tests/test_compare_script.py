import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def tiny_flickr(tmp_path):
    """A 3-image Flickr8k-format fixture built from synthetic images: tests never depend on the (excluded) local dataset."""
    import numpy as np
    from PIL import Image
    caps, imgs = tmp_path / "captions", tmp_path / "images"
    caps.mkdir()
    imgs.mkdir()
    rng = np.random.default_rng(0)
    names = ["a.jpg", "b.jpg", "c.jpg"]
    for n in names:
        Image.fromarray((rng.random((120, 160, 3)) * 255).astype("uint8")).save(imgs / n)
    (caps / "Flickr8k.token.txt").write_text("".join(f"{n}#{i}\tA picture number {i} .\n" for n in names for i in range(5)))
    for split in ("train", "dev", "test"):
        (caps / f"Flickr_8k.{split}Images.txt").write_text("\n".join(names) + "\n")
    return ["--captions-dir", str(caps), "--images-dir", str(imgs)]


def test_simulated_run_is_labelled_and_never_in_the_real_results_dir(tmp_path, tiny_flickr):
    r = subprocess.run([sys.executable, "scripts/compare_vision_models.py", "--simulate", "--num", "2", "--systems", "A,D", "--results-dir", str(tmp_path),
                        "--run-name", "t", *tiny_flickr], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    d = tmp_path / "SIMULATED_t"
    assert d.exists() and not (tmp_path / "t").exists()
    s = json.loads((d / "summary.json").read_text())
    assert s["simulated"] is True and all(v["simulated"] for v in s["systems"].values() if v["status"] == "ok")
    assert "SIMULATED" in (d / "summary.md").read_text()


def test_unavailable_systems_report_not_run_without_numbers(tmp_path, tiny_flickr):
    env = {k: v for k, v in __import__("os").environ.items() if not k.startswith(("EAIC_", "ANTHROPIC", "OPENAI", "GEMINI", "GOOGLE"))}
    env["HF_HUB_OFFLINE"] = "1"
    r = subprocess.run([sys.executable, "scripts/compare_vision_models.py", "--num", "1", "--systems", "C", "--results-dir", str(tmp_path), "--run-name", "t", *tiny_flickr],
                       cwd=ROOT, capture_output=True, text=True, env=env, timeout=300)
    s = json.loads((tmp_path / "t" / "summary.json").read_text())
    assert s["systems"]["C"]["status"] == "not_run" and "metrics" not in s["systems"]["C"]
    assert "disabled" in s["systems"]["C"]["reason"]
