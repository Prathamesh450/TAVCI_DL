"""Dataset loading, caption metrics, threshold tuning, ablations and reporting.

Design rules
------------
* Identical tokenisation / normalisation for every system and for references.
* The decision thresholds are tuned **only on the validation split**; the test
  split is touched once, for the final comparison.
* Selection is a pure function of cached signals, so tuning and ablations never
  re-run a neural model.
* Nothing in this module fabricates numbers: unavailable metrics are returned
  as ``None`` together with the reason.
"""
from __future__ import annotations

import csv
import itertools
import json
import math
import random
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from config import CANDIDATE_ORDER, EXPERIMENT_LABELS, EXPERIMENT_TO_CANDIDATE, SelectorConfig
from .caption_selector import AdaptiveCaptionSelector
from .reliability_analyzer import CandidateSignals

# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
IMAGE_EXTS = (".jpg", ".jpeg", ".png")


@dataclass
class Sample:
    image_id: str
    image_path: Path
    references: List[str]


def _existing(images_dir: Path, name: str) -> Optional[Path]:
    p = images_dir / name
    return p if p.exists() else None


def load_flickr8k(captions_dir: Path, images_dir: Path, split: str = "all") -> List[Sample]:
    """Load Flickr8k. Supports ``Flickr8k.token.txt`` (``img.jpg#k<TAB>caption``) and the
    Kaggle ``captions.txt`` CSV (``image,caption``). ``split``: all | train | dev | test.

    Only samples whose image file exists are returned (so small subsets work).
    """
    captions_dir, images_dir = Path(captions_dir), Path(images_dir)
    refs: Dict[str, List[str]] = {}
    token = captions_dir / "Flickr8k.token.txt"
    csv_path = captions_dir / "captions.txt"
    if token.exists():
        for line in token.read_text(encoding="utf-8").splitlines():
            if "\t" not in line:
                continue
            key, cap = line.split("\t", 1)
            refs.setdefault(key.split("#")[0], []).append(cap.strip())
    elif csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                refs.setdefault(row["image"].strip(), []).append(row["caption"].strip())
    else:
        raise FileNotFoundError(
            f"No caption file found in {captions_dir}. Expected Flickr8k.token.txt or captions.txt. "
            "Run `python scripts/prepare_dataset.py` (see README, 'Dataset setup').")

    allowed: Optional[set] = None
    split_files = {"train": "Flickr_8k.trainImages.txt", "dev": "Flickr_8k.devImages.txt",
                   "test": "Flickr_8k.testImages.txt"}
    if split != "all":
        sf = captions_dir / split_files[split]
        if sf.exists():
            allowed = {ln.strip() for ln in sf.read_text(encoding="utf-8").splitlines() if ln.strip()}
        else:  # no official split file: deterministic hash-based 80/10/10 split
            allowed = {k for k in refs if _hash_split(k) == split}
    out = []
    for name in sorted(refs):
        if allowed is not None and name not in allowed:
            continue
        p = _existing(images_dir, name)
        if p is not None:
            out.append(Sample(name, p, refs[name]))
    return out


def _hash_split(name: str) -> str:
    h = sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 10
    return "train" if h < 8 else "dev" if h == 8 else "test"


def load_coco(annotation_json: Path, images_dir: Path) -> List[Sample]:
    """Load COCO-style caption annotations (``images`` + ``annotations`` lists)."""
    data = json.loads(Path(annotation_json).read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in data["images"]}
    refs: Dict[int, List[str]] = {}
    for a in data["annotations"]:
        refs.setdefault(a["image_id"], []).append(a["caption"].strip())
    out = []
    for iid, caps in sorted(refs.items()):
        p = _existing(Path(images_dir), files.get(iid, ""))
        if p is not None:
            out.append(Sample(files[iid], p, caps))
    return out


def split_samples(samples: Sequence[Sample], val_frac: float = 0.5, seed: int = 42
                  ) -> Tuple[List[Sample], List[Sample]]:
    """Deterministic val/test split for datasets without official splits (COCO, folders)."""
    items = sorted(samples, key=lambda s: s.image_id)
    random.Random(seed).shuffle(items)
    k = int(round(len(items) * val_frac))
    return items[:k], items[k:]


def subsample(samples: Sequence[Sample], n: int, seed: int = 42) -> List[Sample]:
    """Seeded random subset of size ``n`` (0 = all), returned in a stable order."""
    items = sorted(samples, key=lambda s: s.image_id)
    if n and n < len(items):
        items = random.Random(seed).sample(items, n)
        items.sort(key=lambda s: s.image_id)
    return items


# --------------------------------------------------------------------------- #
# Text normalisation + metrics
# --------------------------------------------------------------------------- #
_PUNCT = re.compile(r"[^a-z0-9\s]")


def normalize_caption(text: str) -> str:
    """Lower-case, strip punctuation, collapse whitespace (applied to ALL systems and references)."""
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


METRIC_NAMES = ["BLEU-1", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr"]


@dataclass
class MetricResult:
    corpus: Dict[str, Optional[float]]
    per_image: Dict[str, Dict[str, float]]          # metric -> image_id -> score
    unavailable: Dict[str, str]                     # metric -> reason


def compute_metrics(preds: Mapping[str, str], refs: Mapping[str, Sequence[str]],
                    use_meteor: bool = True, use_cider: bool = True) -> MetricResult:
    """BLEU-1/4, METEOR, ROUGE-L, CIDEr using the reference COCO-caption implementations
    (``pycocoevalcap``). METEOR needs Java; any metric that cannot be computed is reported
    as ``None`` with the reason instead of being silently dropped."""
    ids = sorted(preds)
    gts = {i: [normalize_caption(r) for r in refs[i]] for i in ids}
    res = {i: [normalize_caption(preds[i])] for i in ids}
    corpus: Dict[str, Optional[float]] = {m: None for m in METRIC_NAMES}
    per: Dict[str, Dict[str, float]] = {}
    why: Dict[str, str] = {}
    if not ids:
        return MetricResult(corpus, per, {m: "no samples" for m in METRIC_NAMES})

    def store(name: str, score: float, arr: Sequence[float]) -> None:
        corpus[name] = float(score)
        per[name] = {i: float(v) for i, v in zip(ids, arr)}

    try:
        from pycocoevalcap.bleu.bleu import Bleu
        scores, arrs = Bleu(4).compute_score(gts, res, verbose=0)
        store("BLEU-1", scores[0], arrs[0])
        store("BLEU-4", scores[3], arrs[3])
    except Exception as exc:
        why["BLEU-1"] = why["BLEU-4"] = f"{type(exc).__name__}: {exc}"
    try:
        from pycocoevalcap.rouge.rouge import Rouge
        s, a = Rouge().compute_score(gts, res)
        store("ROUGE-L", s, a)
    except Exception as exc:
        why["ROUGE-L"] = f"{type(exc).__name__}: {exc}"
    if use_cider:
        try:
            from pycocoevalcap.cider.cider import Cider
            s, a = Cider().compute_score(gts, res)
            store("CIDEr", s, a)
        except Exception as exc:
            why["CIDEr"] = f"{type(exc).__name__}: {exc}"
    else:
        why["CIDEr"] = "disabled by user"
    if use_meteor:
        try:
            from pycocoevalcap.meteor.meteor import Meteor
            m = Meteor()
            s, a = m.compute_score(gts, res)
            store("METEOR", s, a)
            try:
                m.close()
            except Exception:
                pass
        except Exception as exc:
            why["METEOR"] = f"{type(exc).__name__}: {exc} (METEOR needs a Java runtime)"
    else:
        why["METEOR"] = "disabled by user"
    return MetricResult(corpus, per, why)


# --------------------------------------------------------------------------- #
# Records (cached per-image signals) and experiment definitions
# --------------------------------------------------------------------------- #
@dataclass
class ImageRecord:
    image_id: str
    signals: Dict[str, CandidateSignals]
    total_ms: float = 0.0
    analysis_ms: float = 0.0

    def to_dict(self) -> dict:
        return {"image_id": self.image_id, "total_ms": self.total_ms, "analysis_ms": self.analysis_ms,
                "signals": {k: s.to_dict() for k, s in self.signals.items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ImageRecord":
        return cls(d["image_id"], {k: CandidateSignals.from_dict(v) for k, v in d["signals"].items()},
                   d.get("total_ms", 0.0), d.get("analysis_ms", 0.0))


def save_records(records: Sequence[ImageRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r.to_dict()) + "\n")


def load_records(path: Path) -> List[ImageRecord]:
    with open(path, encoding="utf-8") as f:
        return [ImageRecord.from_dict(json.loads(ln)) for ln in f if ln.strip()]


def select_for_all(records: Sequence[ImageRecord], cfg: SelectorConfig):
    """Run the selector on every record; returns {image_id: SelectionResult}."""
    sel = AdaptiveCaptionSelector(cfg)
    return {r.image_id: sel.select({k: v for k, v in r.signals.items() if k != "secondary"})
            for r in records}


ABLATIONS: Dict[str, Dict[str, Any]] = {
    "full": {},
    "no_clip": {"ignore_clip": True},
    "no_agreement": {"w_agreement": 0.0},
    "no_sensitivity": {"w_stability": 0.0, "harm_sensitivity": float("inf")},
    "no_quality_indicators": {"w_quality": 0.0},
    "no_harm_check": {"enable_harm_check": False},
    "clip_only": {"w_agreement": 0.0, "w_stability": 0.0, "w_quality": 0.0, "enable_harm_check": False},
}


def ablation_config(base: SelectorConfig, name: str) -> SelectorConfig:
    return replace(base, **ABLATIONS[name])


# --------------------------------------------------------------------------- #
# Threshold tuning on the validation split
# --------------------------------------------------------------------------- #
def tune_objective(per_image: Mapping[str, Mapping[str, float]], metric: str) -> Dict[str, Dict[str, float]]:
    """Return {candidate_key: {image_id: score}} for the tuning metric."""
    return {k: dict(v[metric]) for k, v in per_image.items() if metric in v}


DEFAULT_GRID = {
    "switch_margin": [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 1.0],   # 1.0 == never switch
    "harm_sensitivity": [0.15, 0.30, 0.50, 0.80, float("inf")],
    "harm_clip_drop": [0.0, 0.02, 0.05],
    "w_clip": [0.3, 0.5, 0.7],
    "w_agreement": [0.10, 0.25, 0.40],
}


def tune_selector(records: Sequence[ImageRecord], score_by_candidate: Mapping[str, Mapping[str, float]],
                  base: SelectorConfig, grid: Optional[Mapping[str, Sequence[float]]] = None
                  ) -> Tuple[SelectorConfig, List[dict]]:
    """Grid-search the selector on VALIDATION records.

    Objective: mean per-image score (of the chosen tuning metric) of the selected caption.
    Ties are broken towards the most conservative setting (largest switch_margin).
    ``switch_margin = 1.0`` reproduces baseline A, so the search can always fall back to it.
    """
    grid = grid or DEFAULT_GRID
    names = list(grid)
    log: List[dict] = []
    best: Tuple[float, float, SelectorConfig] = (-math.inf, -math.inf, base)
    for combo in itertools.product(*[grid[n] for n in names]):
        cfg = replace(base, **dict(zip(names, combo)))
        sel = AdaptiveCaptionSelector(cfg)
        total, n = 0.0, 0
        for r in records:
            chosen = sel.select({k: v for k, v in r.signals.items() if k != "secondary"}).selected_key
            sc = score_by_candidate.get(chosen, {}).get(r.image_id)
            if sc is not None:
                total += sc
                n += 1
        obj = total / max(n, 1)
        log.append({**dict(zip(names, [None if (isinstance(c, float) and math.isinf(c)) else c
                                       for c in combo])), "objective": obj})
        key = (round(obj, 10), cfg.switch_margin)
        if key > (round(best[0], 10), best[1]):
            best = (obj, cfg.switch_margin, cfg)
    return best[2], log


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0
                     ) -> Dict[str, float]:
    """Mean paired difference (b - a) with a 95 % bootstrap percentile interval."""
    x = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if x.size == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return {"mean_diff": float(x.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "n": int(x.size)}


def selection_statistics(records: Sequence[ImageRecord], selections: Mapping[str, Any]) -> Dict[str, Any]:
    n = len(records)
    counts: Dict[str, int] = {}
    flagged_unc = harmful_any = 0
    harmful_by_key: Dict[str, int] = {}
    for r in records:
        s = selections[r.image_id]
        counts[s.selected_key] = counts.get(s.selected_key, 0) + 1
        flagged_unc += int(s.uncertain)
        harmful_any += int(bool(s.harmful))
        for k in s.harmful:
            harmful_by_key[k] = harmful_by_key.get(k, 0) + 1
    orig = counts.get("original", 0)
    return {
        "n_images": n, "selected_counts": counts,
        "original_selected": orig, "enhanced_selected": n - orig,
        "pct_flagged_uncertain": 100.0 * flagged_unc / max(n, 1),
        "pct_with_harmful_enhancement": 100.0 * harmful_any / max(n, 1),
        "harmful_flag_counts": harmful_by_key,
    }


def caption_change_statistics(records: Sequence[ImageRecord]) -> Dict[str, Dict[str, float]]:
    """How often / how much each enhancement changes the BLIP caption relative to the original."""
    out: Dict[str, Dict[str, float]] = {}
    for key in [k for k in CANDIDATE_ORDER if k != "original"]:
        sens, changed = [], 0
        for r in records:
            if key in r.signals:
                sens.append(r.signals[key].sensitivity)
                changed += int(r.signals[key].caption.strip().lower() != r.signals["original"].caption.strip().lower())
        if sens:
            out[key] = {"pct_caption_changed": 100.0 * changed / len(sens),
                        "mean_sensitivity": float(np.mean(sens))}
    return out


def timing_statistics(records: Sequence[ImageRecord]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {"enhancement_ms": {}, "caption_ms": {}, "pipeline": {}}
    for key in CANDIDATE_ORDER:
        e = [r.signals[key].enhancement_time_ms for r in records if key in r.signals]
        c = [r.signals[key].caption_time_ms for r in records if key in r.signals]
        if e:
            out["enhancement_ms"][key] = float(np.mean(e))
        if c:
            out["caption_ms"][key] = float(np.mean(c))
    out["pipeline"] = {"mean_total_ms_per_image": float(np.mean([r.total_ms for r in records])) if records else 0.0,
                       "mean_reliability_analysis_ms": float(np.mean([r.analysis_ms for r in records])) if records else 0.0}
    return out


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def write_results_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, float) and math.isinf(o):
        return None
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def dump_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def clean(x: Any) -> Any:
        if isinstance(x, float) and (math.isinf(x) or math.isnan(x)):
            return None
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        return x
    with open(path, "w", encoding="utf-8") as f:
        json.dump(clean(obj), f, indent=2, default=json_default)


def make_charts(out_dir: Path, rows: Sequence[Mapping[str, Any]], stats: Mapping[str, Any],
                timing: Mapping[str, Any], ablation_rows: Sequence[Mapping[str, Any]],
                title_suffix: str = "") -> List[Path]:
    """Save PNG charts (matplotlib, headless backend)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    metrics = [m for m in METRIC_NAMES if any(r.get(m) is not None for r in rows)]
    if metrics and rows:
        fig, ax = plt.subplots(figsize=(11, 5))
        width = 0.8 / len(rows)
        x = np.arange(len(metrics))
        for i, r in enumerate(rows):
            ax.bar(x + i * width, [r.get(m) or 0.0 for m in metrics], width, label=r["experiment"])
        ax.set_xticks(x + width * (len(rows) - 1) / 2)
        ax.set_xticklabels(metrics)
        ax.set_ylabel("score")
        ax.set_title("Caption quality by configuration" + title_suffix)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        p = out_dir / "metrics_comparison.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    if stats.get("selected_counts"):
        fig, ax = plt.subplots(figsize=(6, 4))
        keys = list(stats["selected_counts"])
        ax.bar(keys, [stats["selected_counts"][k] for k in keys], color="#4c78a8")
        ax.set_ylabel("images")
        ax.set_title("Which candidate the adaptive method selected" + title_suffix)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        p = out_dir / "selection_distribution.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    if timing.get("caption_ms"):
        fig, ax = plt.subplots(figsize=(7, 4))
        keys = list(timing["caption_ms"])
        ax.bar(keys, [timing["enhancement_ms"].get(k, 0.0) for k in keys], label="enhancement")
        ax.bar(keys, [timing["caption_ms"][k] for k in keys],
               bottom=[timing["enhancement_ms"].get(k, 0.0) for k in keys], label="captioning")
        ax.set_ylabel("ms per image")
        ax.set_title("Mean processing time per candidate" + title_suffix)
        ax.legend()
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        p = out_dir / "processing_time.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
    if ablation_rows:
        main_metric = next((m for m in ("CIDEr", "ROUGE-L", "BLEU-4") if ablation_rows[0].get(m) is not None), None)
        if main_metric:
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.barh([r["variant"] for r in ablation_rows], [r.get(main_metric) or 0.0 for r in ablation_rows],
                    color="#59a14f")
            ax.set_xlabel(main_metric)
            ax.set_title("Ablation of reliability signals" + title_suffix)
            fig.tight_layout()
            p = out_dir / "ablation.png"
            fig.savefig(p, dpi=150)
            plt.close(fig)
            paths.append(p)
    return paths
