#!/usr/bin/env python
"""Run the experiments A-F (+ ablations) on a reference-caption dataset.

Protocol
--------
1. Candidate captions + reliability signals are computed once per image and cached
   (``records_val.jsonl`` / ``records_test.jsonl``).
2. Selector thresholds/weights are tuned on the VALIDATION split only
   (objective: mean per-image score of the chosen tuning metric).
3. The TEST split is used once: configurations A-E (fixed enhancement) and
   F (tuned adaptive selection), plus ablations and an oracle upper bound
   (analysis only - it uses the references).
4. Everything is exported to ``results/<run>/`` (CSV, JSON, PNG).

Examples
--------
    python scripts/run_evaluation.py --num-val 50 --num-test 100
    python scripts/run_evaluation.py --dataset coco --coco-json data/captions/captions_val2017.json \
           --images-dir data/images --num-val 50 --num-test 100
    python scripts/run_evaluation.py --backend stub      # plumbing test ONLY, not a result
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
import traceback
from dataclasses import asdict, replace
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))  # works with `python -I`

from config import (CAPTIONS_DIR, CANDIDATE_ORDER, CLIP_MODEL, EXPERIMENT_LABELS,  # noqa: E402
                    EXPERIMENT_TO_CANDIDATE, IMAGES_DIR, PRIMARY_CAPTIONER, RESULTS_DIR,
                    SECONDARY_CAPTIONER, AppConfig, SelectorConfig)
from src import evaluation as ev  # noqa: E402
from src.caption_generator import ModelLoadError, detect_device, get_captioner  # noqa: E402
from src.pipeline import CaptioningPipeline  # noqa: E402
from src.reliability_analyzer import ClipScorer, ClipTextEmbedder, LexicalEmbedder  # noqa: E402

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **_):  # type: ignore
        return x


def build_pipeline(args: argparse.Namespace, cfg: AppConfig) -> CaptioningPipeline:
    if args.backend == "stub":
        from src.stubs import StubCaptioner, StubImageTextScorer
        return CaptioningPipeline(StubCaptioner(), StubImageTextScorer(), config=cfg)
    device = args.device or detect_device()
    captioner = get_captioner("blip", device=device, config=cfg.caption)
    clip = ClipScorer(device=device)
    embedder = ClipTextEmbedder(clip) if args.embedder == "clip" else LexicalEmbedder()
    secondary = get_captioner("vit-gpt2", device=device, config=cfg.caption) if args.use_secondary else None
    return CaptioningPipeline(captioner, clip, embedder, secondary, cfg)


def compute_records(pipe: CaptioningPipeline, samples: List[ev.Sample], cache: Path, reuse: bool,
                    err_log: Path, label: str) -> List[ev.ImageRecord]:
    if reuse and cache.exists():
        recs = ev.load_records(cache)
        if {r.image_id for r in recs} == {s.image_id for s in samples}:
            print(f"[cache] {label}: reusing {len(recs)} records from {cache.name}")
            return recs
    recs: List[ev.ImageRecord] = []
    for s in tqdm(samples, desc=f"{label} images"):
        try:
            res = pipe.run(s.image_path, selector_config=replace(pipe.config.selector,
                                                                use_secondary_on_uncertain=False))
            recs.append(ev.ImageRecord(s.image_id, res.signals, res.timings_ms["total_ms"],
                                       res.timings_ms["reliability_analysis_ms"]))
        except ModelLoadError:
            raise  # nothing can work without the models: stop with the helpful message
        except Exception:
            with open(err_log, "a", encoding="utf-8") as f:
                f.write(f"{s.image_id}\n{traceback.format_exc()}\n")
            print(f"[warn] skipped {s.image_id} (see {err_log.name})")
    ev.save_records(recs, cache)
    return recs


def candidate_predictions(recs: List[ev.ImageRecord]) -> Dict[str, Dict[str, str]]:
    return {k: {r.image_id: r.signals[k].caption for r in recs if k in r.signals}
            for k in CANDIDATE_ORDER}


def metric_row(name: str, mr: ev.MetricResult, **extra) -> dict:
    return {"experiment": name, **{m: mr.corpus.get(m) for m in ev.METRIC_NAMES}, **extra}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=["flickr8k", "coco"], default="flickr8k")
    ap.add_argument("--captions-dir", type=Path, default=CAPTIONS_DIR)
    ap.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    ap.add_argument("--coco-json", type=Path, help="COCO-style caption annotation file")
    ap.add_argument("--num-val", type=int, default=50, help="validation images (0 = all available)")
    ap.add_argument("--num-test", type=int, default=100, help="test images (0 = all available)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--backend", choices=["real", "stub"], default="real",
                    help="'stub' uses deterministic test doubles: plumbing check only, NOT a result")
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    ap.add_argument("--embedder", choices=["clip", "lexical"], default="clip")
    ap.add_argument("--use-secondary", action="store_true",
                    help="add experiment G: ViT-GPT2 fallback for uncertain cases")
    ap.add_argument("--tune-metric", default="CIDEr", choices=["CIDEr", "ROUGE-L", "METEOR", "BLEU-4"])
    ap.add_argument("--no-tune", action="store_true", help="skip tuning, use default selector config")
    ap.add_argument("--no-meteor", action="store_true", help="skip METEOR (needs Java)")
    ap.add_argument("--no-cider", action="store_true")
    ap.add_argument("--reuse-cache", action="store_true", help="reuse cached records of the same run name")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run = args.run_name or f"{'STUB_' if args.backend == 'stub' else ''}{args.dataset}_{stamp}"
    out = args.results_dir / run
    out.mkdir(parents=True, exist_ok=True)
    err_log = out / "errors.log"
    if args.backend == "stub":
        (out / "NOT_RESULTS_STUB_BACKEND.txt").write_text(
            "This run used deterministic test doubles (src/stubs.py), NOT BLIP/CLIP.\n"
            "It only verifies that the evaluation plumbing works. Its numbers carry no scientific meaning.\n")

    # ---------------- data ---------------- #
    if args.dataset == "flickr8k":
        val_all = ev.load_flickr8k(args.captions_dir, args.images_dir, "dev")
        test_all = ev.load_flickr8k(args.captions_dir, args.images_dir, "test")
    else:
        if not args.coco_json:
            sys.exit("--coco-json is required for --dataset coco")
        val_all, test_all = ev.split_samples(ev.load_coco(args.coco_json, args.images_dir), 0.5, args.seed)
    if not val_all or not test_all:
        sys.exit(f"Not enough images found (val={len(val_all)}, test={len(test_all)}). "
                 "Run `python scripts/prepare_dataset.py` first (see README).")
    val = ev.subsample(val_all, args.num_val, args.seed)
    test = ev.subsample(test_all, args.num_test, args.seed)
    assert not ({s.image_id for s in val} & {s.image_id for s in test}), "val/test overlap"
    print(f"[data] validation={len(val)} test={len(test)} images ({args.dataset}, backend={args.backend})")

    cfg = AppConfig()
    try:
        pipe = build_pipeline(args, cfg)
        rec_val = compute_records(pipe, val, out / "records_val.jsonl", args.reuse_cache, err_log, "val")
        rec_test = compute_records(pipe, test, out / "records_test.jsonl", args.reuse_cache, err_log, "test")
    except ModelLoadError as exc:
        sys.exit(f"\n[fatal] {exc}\n\nNo results were produced. See README ('Models') for offline setup. "
                 "Use --backend stub only to test the plumbing.")

    refs_val = {s.image_id: s.references for s in val}
    refs_test = {s.image_id: s.references for s in test}
    use_m, use_c = not args.no_meteor, not args.no_cider

    # ---------------- validation: per-candidate scores + tuning ---------------- #
    cand_val = candidate_predictions(rec_val)
    val_metrics = {k: ev.compute_metrics({i: c for i, c in cand_val[k].items()}, refs_val, use_m, use_c)
                   for k in CANDIDATE_ORDER}
    tune_metric = args.tune_metric if val_metrics["original"].corpus.get(args.tune_metric) is not None else "ROUGE-L"
    score_val = ev.tune_objective({k: v.per_image for k, v in val_metrics.items()}, tune_metric)
    tuned_cfg, tune_log = cfg.selector, []
    if not args.no_tune:
        t0 = time.perf_counter()
        tuned_cfg, tune_log = ev.tune_selector(rec_val, score_val, cfg.selector)
        print(f"[tune] {len(tune_log)} configs on validation ({tune_metric}) in {time.perf_counter() - t0:.1f}s")
    val_baseline = float(np.mean(list(score_val["original"].values())))
    val_best = max(l["objective"] for l in tune_log) if tune_log else None
    ev.dump_json({"tune_metric": tune_metric, "val_baseline_A": val_baseline, "val_best": val_best,
                  "tuned_config": asdict(tuned_cfg), "default_config": asdict(cfg.selector),
                  "grid_results": tune_log}, out / "tuning.json")

    # ---------------- test: experiments A-F ---------------- #
    cand_test = candidate_predictions(rec_test)
    test_metrics = {k: ev.compute_metrics(cand_test[k], refs_test, use_m, use_c) for k in CANDIDATE_ORDER}
    sel_test = ev.select_for_all(rec_test, tuned_cfg)
    preds_F = {i: s.selected_caption for i, s in sel_test.items()}
    metrics_F = ev.compute_metrics(preds_F, refs_test, use_m, use_c)

    rows = []
    for exp, key in EXPERIMENT_TO_CANDIDATE.items():
        rows.append(metric_row(EXPERIMENT_LABELS[exp], test_metrics[key], id=exp))
    stats = ev.selection_statistics(rec_test, sel_test)
    rows.append(metric_row(EXPERIMENT_LABELS["F"], metrics_F, id="F"))

    per_img = {k: test_metrics[k].per_image for k in CANDIDATE_ORDER}
    pm = tune_metric
    boot = {}
    # per_img[candidate][metric][image_id] -> per-image score (see MetricResult.per_image)
    base_scores = [per_img["original"][pm][r.image_id] for r in rec_test] if pm in per_img["original"] else []
    if base_scores:
        f_scores = [per_img[sel_test[r.image_id].selected_key][pm][r.image_id] for r in rec_test]
        boot["F_vs_A"] = ev.paired_bootstrap(base_scores, f_scores, seed=args.seed)
        for exp, key in EXPERIMENT_TO_CANDIDATE.items():
            if exp != "A":
                boot[f"{exp}_vs_A"] = ev.paired_bootstrap(
                    base_scores, [per_img[key][pm][r.image_id] for r in rec_test], seed=args.seed)

    # oracle upper bound (analysis only: uses references)
    oracle = {}
    for r in rec_test:
        best = max(CANDIDATE_ORDER, key=lambda k: (per_img[k][pm][r.image_id] if pm in per_img[k] else -1,
                                                   -CANDIDATE_ORDER.index(k)))
        oracle[r.image_id] = r.signals[best].caption
    oracle_metrics = ev.compute_metrics(oracle, refs_test, use_m, use_c)
    rows.append(metric_row("Oracle best-of-5 (analysis only; uses references)", oracle_metrics, id="oracle"))

    # ablations (all use the tuned thresholds, with one signal removed)
    abl_rows = []
    for name in ev.ABLATIONS:
        sel = ev.select_for_all(rec_test, ev.ablation_config(tuned_cfg, name))
        mr = ev.compute_metrics({i: s.selected_caption for i, s in sel.items()}, refs_test, use_m, use_c)
        st = ev.selection_statistics(rec_test, sel)
        abl_rows.append({"variant": name, **{m: mr.corpus.get(m) for m in ev.METRIC_NAMES},
                         "enhanced_selected": st["enhanced_selected"], "original_selected": st["original_selected"],
                         "pct_flagged_uncertain": st["pct_flagged_uncertain"]})

    # optional G: secondary captioner for uncertain cases
    g_info: Optional[dict] = None
    if args.use_secondary and args.backend == "real":
        unc = [s for s in test if sel_test[s.image_id].uncertain]
        preds_G = dict(preds_F)
        adopted = failed = 0
        scfg = replace(tuned_cfg, use_secondary_on_uncertain=True)
        for s in tqdm(unc, desc="secondary (uncertain only)"):
            try:
                res = pipe.run(s.image_path, selector_config=scfg)
                if res.secondary_error:
                    failed += 1
                    continue
                preds_G[s.image_id] = res.selection.selected_caption
                adopted += int(res.selection.selected_key == "secondary")
            except ModelLoadError:
                failed += len(unc)
                print("[warn] secondary model unavailable; experiment G skipped")
                break
        if failed < max(len(unc), 1) or not unc:
            mg = ev.compute_metrics(preds_G, refs_test, use_m, use_c)
            rows.insert(-1, metric_row("G: Proposed + secondary fallback", mg, id="G"))
            g_info = {"uncertain_images": len(unc), "secondary_adopted": adopted, "secondary_failed": failed}

    # ---------------- exports ---------------- #
    timing = ev.timing_statistics(rec_test)
    change = ev.caption_change_statistics(rec_test)
    for r in rows:
        r["n_images"] = len(test)
    ev.write_results_csv(out / "results.csv", rows)
    ev.write_results_csv(out / "ablation.csv", abl_rows)
    unavailable = {k: v.unavailable for k, v in test_metrics.items() if v.unavailable}
    full = {
        "run": run, "backend": args.backend, "is_real_model_result": args.backend == "real",
        "timestamp": stamp, "dataset": args.dataset, "n_val": len(val), "n_test": len(test),
        "seed": args.seed, "tune_metric": tune_metric, "tuned_selector_config": asdict(tuned_cfg),
        "experiments": rows, "ablation": abl_rows, "selection_statistics": stats,
        "caption_change_statistics": change, "timing_statistics": timing,
        "paired_bootstrap_vs_A": boot, "secondary_experiment": g_info,
        "unavailable_metrics": unavailable,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "device": args.device or detect_device(),
                        "models": {"captioner": PRIMARY_CAPTIONER, "clip": CLIP_MODEL,
                                   "secondary": SECONDARY_CAPTIONER if args.use_secondary else None}},
        "notes": ["CIDEr IDF statistics are computed from the evaluated subset only.",
                  "Oracle uses reference captions and is not a deployable method."],
    }
    ev.dump_json(full, out / "results.json")
    ev.dump_json({"references": refs_test,
                  "predictions": {**{EXPERIMENT_LABELS[e]: cand_test[k] for e, k in EXPERIMENT_TO_CANDIDATE.items()},
                                  EXPERIMENT_LABELS["F"]: preds_F, "oracle": oracle}},
                 out / "predictions_test.json")
    ev.dump_json({i: s.to_dict() for i, s in sel_test.items()}, out / "selection_explanations_test.json")
    figs = ev.make_charts(out / "figures", rows, stats, timing, abl_rows,
                          " [STUB - NOT RESULTS]" if args.backend == "stub" else "")

    print("\n=== Test-set results ===")
    for r in rows:
        print(f"{r['experiment'][:52]:52s} " + " ".join(
            f"{m}={r[m]:.3f}" if r.get(m) is not None else f"{m}=n/a" for m in ev.METRIC_NAMES))
    print(f"\nselected original: {stats['original_selected']}  enhanced: {stats['enhanced_selected']}  "
          f"flagged uncertain: {stats['pct_flagged_uncertain']:.1f}%")
    if boot.get("F_vs_A"):
        b = boot["F_vs_A"]
        print(f"F - A on {pm}: {b['mean_diff']:+.4f}  95% CI [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]")
    print(f"\nOutputs written to {out} ({len(figs)} figures)")


if __name__ == "__main__":
    main()
