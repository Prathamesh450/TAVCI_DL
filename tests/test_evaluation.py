"""Dataset loaders, metrics, tuning, statistics and export utilities."""
from __future__ import annotations

import json
import importlib.util
import shutil

import numpy as np
import pytest
from PIL import Image

from config import SelectorConfig
from src import evaluation as ev
from tests.conftest import make_sig


def _write_images(d, names):
    d.mkdir(parents=True, exist_ok=True)
    for n in names:
        Image.new("RGB", (16, 16)).save(d / n)


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def test_flickr8k_token_format_and_official_splits(tmp_path):
    caps, imgs = tmp_path / "c", tmp_path / "i"
    caps.mkdir()
    (caps / "Flickr8k.token.txt").write_text(
        "a.jpg#0\tA dog runs .\na.jpg#1\tA brown dog .\nb.jpg#0\tA man rides .\nghost.jpg#0\tmissing image .\n")
    (caps / "Flickr_8k.devImages.txt").write_text("a.jpg\n")
    (caps / "Flickr_8k.testImages.txt").write_text("b.jpg\nghost.jpg\n")
    _write_images(imgs, ["a.jpg", "b.jpg"])
    dev = ev.load_flickr8k(caps, imgs, "dev")
    test = ev.load_flickr8k(caps, imgs, "test")
    assert [s.image_id for s in dev] == ["a.jpg"] and dev[0].references == ["A dog runs .", "A brown dog ."]
    assert [s.image_id for s in test] == ["b.jpg"], "samples without an image file are skipped"
    assert {s.image_id for s in ev.load_flickr8k(caps, imgs, "all")} == {"a.jpg", "b.jpg"}


def test_flickr8k_kaggle_csv_format(tmp_path):
    caps, imgs = tmp_path / "c", tmp_path / "i"
    caps.mkdir()
    (caps / "captions.txt").write_text("image,caption\nx.jpg,A cat sleeps\nx.jpg,\"A cat, asleep\"\n")
    _write_images(imgs, ["x.jpg"])
    s = ev.load_flickr8k(caps, imgs)
    assert s[0].references == ["A cat sleeps", "A cat, asleep"]


def test_flickr8k_missing_captions_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError) as e:
        ev.load_flickr8k(tmp_path, tmp_path)
    assert "prepare_dataset.py" in str(e.value)


def test_coco_loader(tmp_path):
    ann = tmp_path / "ann.json"
    ann.write_text(json.dumps({"images": [{"id": 1, "file_name": "p.jpg"}, {"id": 2, "file_name": "gone.jpg"}],
                               "annotations": [{"image_id": 1, "caption": "A bus."}, {"image_id": 1, "caption": "A red bus."},
                                               {"image_id": 2, "caption": "lost"}]}))
    _write_images(tmp_path / "im", ["p.jpg"])
    s = ev.load_coco(ann, tmp_path / "im")
    assert len(s) == 1 and s[0].image_id == "p.jpg" and len(s[0].references) == 2


def test_splitting_and_subsampling_are_deterministic_and_disjoint(tmp_path):
    samples = [ev.Sample(f"{i}.jpg", tmp_path / f"{i}.jpg", ["x"]) for i in range(40)]
    v1, t1 = ev.split_samples(samples, 0.5, seed=3)
    v2, t2 = ev.split_samples(samples, 0.5, seed=3)
    assert [s.image_id for s in v1] == [s.image_id for s in v2]
    assert not ({s.image_id for s in v1} & {s.image_id for s in t1}) and len(v1) + len(t1) == 40
    sub = ev.subsample(samples, 10, seed=1)
    assert len(sub) == 10 and [s.image_id for s in sub] == [s.image_id for s in ev.subsample(samples, 10, seed=1)]
    assert len(ev.subsample(samples, 0)) == 40


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
REFS = {"1": ["a dog runs on the grass", "a brown dog is running outside"],
        "2": ["a man rides a bike down the road", "a cyclist rides on a street"],
        "3": ["two kids play in a park", "children playing at the playground"]}


def test_normalize_caption():
    assert ev.normalize_caption("A Dog,  runs!! ") == "a dog runs"


needs_coco = pytest.mark.skipif(importlib.util.find_spec("pycocoevalcap") is None, reason="optional dependency: pip install -r requirements/eval.txt")


@needs_coco
def test_perfect_prediction_scores_high_and_bad_prediction_scores_low():
    perfect = {k: v[0] for k, v in REFS.items()}
    bad = {k: "zebra giraffe xylophone" for k in REFS}
    good = ev.compute_metrics(perfect, REFS, use_meteor=False)
    poor = ev.compute_metrics(bad, REFS, use_meteor=False)
    assert good.corpus["BLEU-1"] == pytest.approx(1.0, abs=1e-3)
    assert good.corpus["ROUGE-L"] == pytest.approx(1.0, abs=1e-3)
    assert good.corpus["CIDEr"] > 1.0 and poor.corpus["CIDEr"] == pytest.approx(0.0, abs=1e-6)
    assert poor.corpus["BLEU-1"] < 0.1 and set(good.per_image["CIDEr"]) == set(REFS)
    assert good.unavailable.get("METEOR") == "disabled by user"


@needs_coco
@pytest.mark.skipif(shutil.which("java") is None, reason="METEOR needs Java")
def test_meteor_runs_when_java_available():
    r = ev.compute_metrics({k: v[0] for k, v in REFS.items()}, REFS, use_meteor=True, use_cider=False)
    assert r.corpus["METEOR"] is not None and r.corpus["METEOR"] > 0.9


def test_metrics_are_invariant_to_case_and_punctuation():
    a = ev.compute_metrics({"1": "A dog runs on the grass."}, {"1": REFS["1"]}, use_meteor=False)
    b = ev.compute_metrics({"1": "a dog runs on the grass"}, {"1": REFS["1"]}, use_meteor=False)
    assert a.corpus == b.corpus


def test_empty_input_reports_unavailable_not_crash():
    r = ev.compute_metrics({}, {})
    assert all(v is None for v in r.corpus.values()) and r.unavailable


# --------------------------------------------------------------------------- #
# Tuning / statistics / export
# --------------------------------------------------------------------------- #
def _records(n: int, enhanced_better: bool):
    recs, scores = [], {"original": {}, "denoised": {}}
    for i in range(n):
        iid = f"{i}.jpg"
        recs.append(ev.ImageRecord(iid, {
            "original": make_sig("original", "a thing", 0.18 if enhanced_better else 0.30, agreement=0.8),
            "denoised": make_sig("denoised", "a dog on grass", 0.32 if enhanced_better else 0.22,
                                 agreement=0.8, sensitivity=0.4, severity=0.1)}))
        scores["original"][iid] = 0.1 if enhanced_better else 0.6
        scores["denoised"][iid] = 0.6 if enhanced_better else 0.1
    return recs, scores


def test_tuning_prefers_enhancement_only_when_validation_supports_it():
    base = SelectorConfig()
    recs, sc = _records(12, enhanced_better=True)
    cfg, log = ev.tune_selector(recs, sc, base, grid={"switch_margin": [0.0, 0.03, 1.0]})
    assert cfg.switch_margin < 1.0 and max(l["objective"] for l in log) == pytest.approx(0.6)
    recs, sc = _records(12, enhanced_better=False)
    cfg, _ = ev.tune_selector(recs, sc, base, grid={"switch_margin": [0.0, 0.03, 1.0]})
    chosen = {s.selected_key for s in ev.select_for_all(recs, cfg).values()}
    assert chosen == {"original"}, "must fall back to the original when enhancement does not help"


def test_tuning_ties_choose_most_conservative_margin():
    recs, sc = _records(5, enhanced_better=False)
    for k in sc:
        sc[k] = {i: 0.5 for i in sc[k]}  # all candidates equal -> any setting ties
    cfg, _ = ev.tune_selector(recs, sc, SelectorConfig(), grid={"switch_margin": [0.0, 0.05, 1.0]})
    assert cfg.switch_margin == 1.0


def test_ablation_configs_change_only_the_intended_fields():
    base = SelectorConfig()
    assert ev.ablation_config(base, "full") == base
    assert ev.ablation_config(base, "no_clip").ignore_clip and not base.ignore_clip
    assert ev.ablation_config(base, "no_agreement").w_agreement == 0.0
    assert not ev.ablation_config(base, "no_harm_check").enable_harm_check
    c = ev.ablation_config(base, "clip_only")
    assert (c.w_agreement, c.w_stability, c.w_quality) == (0.0, 0.0, 0.0)


def test_paired_bootstrap():
    same = ev.paired_bootstrap([1, 2, 3], [1, 2, 3])
    assert same["mean_diff"] == 0 and same["ci_low"] == 0 == same["ci_high"]
    up = ev.paired_bootstrap(np.zeros(50), np.linspace(0.5, 1.5, 50))
    assert up["mean_diff"] == pytest.approx(1.0) and up["ci_low"] > 0
    assert np.isnan(ev.paired_bootstrap([], [])["mean_diff"])


def test_selection_and_change_statistics():
    recs, _ = _records(10, enhanced_better=True)
    sel = ev.select_for_all(recs, SelectorConfig(switch_margin=0.0))
    st = ev.selection_statistics(recs, sel)
    assert st["n_images"] == 10 and st["original_selected"] + st["enhanced_selected"] == 10
    ch = ev.caption_change_statistics(recs)
    assert ch["denoised"]["pct_caption_changed"] == 100.0


def test_records_roundtrip_and_exports(tmp_path):
    recs, _ = _records(3, True)
    ev.save_records(recs, tmp_path / "r.jsonl")
    back = ev.load_records(tmp_path / "r.jsonl")
    assert [r.to_dict() for r in back] == [r.to_dict() for r in recs]
    ev.write_results_csv(tmp_path / "o.csv", [{"experiment": "A", "BLEU-1": 0.5}, {"experiment": "B", "METEOR": None}])
    text = (tmp_path / "o.csv").read_text()
    assert "experiment" in text and "METEOR" in text
    ev.dump_json({"x": float("inf"), "y": np.float32(1.5), "p": tmp_path}, tmp_path / "o.json")
    loaded = json.loads((tmp_path / "o.json").read_text())
    assert loaded["x"] is None and loaded["y"] == 1.5


def test_charts_are_written(tmp_path):
    rows = [{"experiment": "A", "BLEU-1": 0.5, "CIDEr": 0.4}, {"experiment": "F", "BLEU-1": 0.52, "CIDEr": 0.41}]
    stats = {"selected_counts": {"original": 7, "denoised": 3}}
    timing = {"caption_ms": {"original": 900.0}, "enhancement_ms": {"original": 0.0}}
    abl = [{"variant": "full", "CIDEr": 0.41}, {"variant": "no_clip", "CIDEr": 0.40}]
    paths = ev.make_charts(tmp_path, rows, stats, timing, abl)
    assert len(paths) == 4 and all(p.exists() and p.stat().st_size > 1000 for p in paths)
