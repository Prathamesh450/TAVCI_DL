"""Metrics beyond BLEU/CIDEr: object hallucination, object recall, document/chart accuracy, uncertainty.

CHAIR-style object hallucination (Rohrbach et al., 2018)
--------------------------------------------------------
    CHAIR_i = (# hallucinated object mentions) / (# object mentions)
    CHAIR_s = (# captions with >= 1 hallucinated object) / (# captions)
A mention is *hallucinated* when the caption names a COCO class that is not in the image's ground-truth object set.
Ground truth should come from instance annotations (COCO ``instances_*.json``). Flickr8k has none, so
:func:`weak_ground_truth` builds a *weak* set from the objects mentioned in the human reference captions. Weak GT
under-counts objects (annotators do not mention everything), therefore CHAIR computed from it OVER-estimates
hallucination; every report using it must say so (``gt_kind="weak:reference-captions"``).

The vocabulary is the 80 COCO classes with a hand-written synonym list (English only; it cannot see objects outside
COCO, so it does not measure hallucination of other objects).

SPICE and BERTScore are NOT implemented here (SPICE needs a Java parser download; BERTScore a model download):
:func:`unavailable_metrics` reports them as unavailable with the reason rather than silently skipping them.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from .text_matching import lemma, tokens

COCO_SYNONYMS: Dict[str, List[str]] = {
    "person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "kid", "baby", "player",
               "lady", "guy", "toddler", "skier", "surfer", "rider", "cyclist", "swimmer", "climber", "crowd", "pedestrian", "biker"],
    "bicycle": ["bicycle", "bike", "cycle"], "car": ["car", "taxi", "sedan", "suv", "van"], "motorcycle": ["motorcycle", "motorbike", "scooter", "moped"],
    "airplane": ["airplane", "aeroplane", "plane", "jet", "aircraft"], "bus": ["bus"], "train": ["train", "locomotive"], "truck": ["truck", "lorry"],
    "boat": ["boat", "ship", "kayak", "canoe", "sailboat", "raft"], "traffic light": ["traffic light", "stoplight"], "fire hydrant": ["hydrant"],
    "stop sign": ["stop sign"], "parking meter": ["parking meter"], "bench": ["bench"], "bird": ["bird", "duck", "seagull", "goose", "pigeon", "parrot"],
    "cat": ["cat", "kitten", "kitty"], "dog": ["dog", "puppy", "pup"], "horse": ["horse", "pony", "foal"], "sheep": ["sheep", "lamb"],
    "cow": ["cow", "cattle", "bull", "calf", "ox"], "elephant": ["elephant"], "bear": ["bear"], "zebra": ["zebra"], "giraffe": ["giraffe"],
    "backpack": ["backpack", "rucksack"], "umbrella": ["umbrella", "parasol"], "handbag": ["handbag", "purse"], "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "skis": ["ski", "skis"], "snowboard": ["snowboard"],
    "sports ball": ["ball", "football", "soccer ball", "basketball", "baseball", "tennis ball"], "kite": ["kite"],
    "baseball bat": ["bat"], "baseball glove": ["glove", "mitt"], "skateboard": ["skateboard"], "surfboard": ["surfboard"],
    "tennis racket": ["racket", "racquet"], "bottle": ["bottle"], "wine glass": ["wine glass"], "cup": ["cup", "mug"], "fork": ["fork"],
    "knife": ["knife"], "spoon": ["spoon"], "bowl": ["bowl"], "banana": ["banana"], "apple": ["apple"], "sandwich": ["sandwich", "burger"],
    "orange": ["orange"], "broccoli": ["broccoli"], "carrot": ["carrot"], "hot dog": ["hot dog"], "pizza": ["pizza"], "donut": ["donut", "doughnut"],
    "cake": ["cake"], "chair": ["chair"], "couch": ["couch", "sofa"], "potted plant": ["plant", "potted plant"], "bed": ["bed"],
    "dining table": ["table"], "toilet": ["toilet"], "tv": ["tv", "television"], "laptop": ["laptop", "notebook computer"], "mouse": ["mouse"],
    "remote": ["remote"], "keyboard": ["keyboard"], "cell phone": ["phone", "cellphone", "smartphone"], "microwave": ["microwave"],
    "oven": ["oven"], "toaster": ["toaster"], "sink": ["sink"], "refrigerator": ["refrigerator", "fridge"], "book": ["book"],
    "clock": ["clock"], "vase": ["vase"], "scissors": ["scissors"], "teddy bear": ["teddy bear", "teddy"], "hair drier": ["hair dryer", "hairdryer"],
    "toothbrush": ["toothbrush"],
}
COCO_CLASSES = list(COCO_SYNONYMS)
_SYN_TO_CLASS: Dict[str, str] = {}
for _c, _syns in COCO_SYNONYMS.items():
    for _s in _syns:
        _SYN_TO_CLASS.setdefault(_s, _c)
_MULTI = sorted((s for s in _SYN_TO_CLASS if " " in s), key=len, reverse=True)
# a word that is only an object in some senses; ignored to avoid false mentions
_AMBIGUOUS = {"orange", "mouse", "bat", "plant", "table", "remote", "tie"}


def mentioned_classes(caption: str, strict: bool = False) -> List[str]:
    """COCO classes mentioned in ``caption`` (one entry per mention, in order). ``strict`` drops ambiguous words
    ('orange', 'mouse', 'bat', 'table', ...) which are frequently not the COCO object."""
    text = " ".join(tokens(caption))
    found: List[Tuple[int, str]] = []
    for ph in _MULTI:
        for m in re.finditer(rf"\b{re.escape(ph)}s?\b", text):
            found.append((m.start(), _SYN_TO_CLASS[ph]))
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    for m in re.finditer(r"[a-z0-9']+", text):
        w = m.group(0)
        c = _SYN_TO_CLASS.get(w) or _SYN_TO_CLASS.get(lemma(w))
        if c and not (strict and (w in _AMBIGUOUS or lemma(w) in _AMBIGUOUS)):
            found.append((m.start(), c))
    return [c for _, c in sorted(found)]


def weak_ground_truth(reference_captions: Sequence[str]) -> Set[str]:
    """Objects mentioned in any human reference caption. WEAK: unmentioned objects are missing from it."""
    out: Set[str] = set()
    for r in reference_captions:
        out.update(mentioned_classes(r, strict=True))
    return out


def chair(captions: Sequence[str], gts: Sequence[Set[str]], strict: bool = True) -> Dict[str, Any]:
    """CHAIR_i / CHAIR_s and object recall. ``gts[i]`` is the ground-truth class set for ``captions[i]``."""
    n_m = n_h = n_cap_h = n_gt = n_hit = 0
    per: List[Dict[str, Any]] = []
    for cap, gt in zip(captions, gts):
        ms = mentioned_classes(cap, strict)
        hall = [m for m in ms if m not in gt]
        n_m += len(ms)
        n_h += len(hall)
        n_cap_h += int(bool(hall))
        mset = set(ms)
        n_gt += len(gt)
        n_hit += len(gt & mset)
        per.append({"mentions": ms, "hallucinated": hall})
    n = max(len(captions), 1)
    return {"chair_i": n_h / n_m if n_m else float("nan"), "chair_s": n_cap_h / n, "object_recall": n_hit / n_gt if n_gt else float("nan"),
            "n_captions": len(captions), "n_mentions": n_m, "n_hallucinated_mentions": n_h, "per_caption": per}


# --------------------------------------------------------------------------- #
# Text / document metrics
# --------------------------------------------------------------------------- #
def levenshtein(a: Sequence[Any], b: Sequence[Any]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    return levenshtein(ref, hyp) / max(len(ref), 1)


def wer(ref: str, hyp: str) -> float:
    r = ref.split()
    return levenshtein(r, hyp.split()) / max(len(r), 1)


def anls(pred: str, golds: Sequence[str], threshold: float = 0.5) -> float:
    """Average Normalised Levenshtein Similarity for ONE question (best over gold answers; <threshold -> 0)."""
    best = 0.0
    p = " ".join(pred.lower().split())
    for g in golds:
        g = " ".join(str(g).lower().split())
        d = levenshtein(p, g) / max(len(p), len(g), 1)
        s = 1.0 - d
        best = max(best, s if s >= threshold else 0.0)
    return best


def _to_float(s: str) -> Optional[float]:
    m = re.search(r"-?\d[\d,]*\.?\d*", str(s))
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def relaxed_correct(pred: str, gold: str, tol: float = 0.05) -> bool:
    """ChartQA-style relaxed accuracy: numbers within ``tol`` relative error; otherwise case-insensitive exact match."""
    pf, gf = _to_float(pred), _to_float(gold)
    if pf is not None and gf is not None:
        return abs(pf - gf) <= tol * abs(gf) if gf != 0 else pf == 0
    return " ".join(str(pred).lower().split()) == " ".join(str(gold).lower().split())


def exact_match(pred: str, gold: str) -> bool:
    n = lambda s: " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())
    return n(pred) == n(gold)


def mc_accuracy(preds: Sequence[str], golds: Sequence[str]) -> float:
    return float(np.mean([str(p).strip().upper()[:1] == str(g).strip().upper()[:1] for p, g in zip(preds, golds)])) if golds else float("nan")


# --------------------------------------------------------------------------- #
# Claim-level / uncertainty metrics
# --------------------------------------------------------------------------- #
def claim_precision_recall(pred_claims: Sequence[Tuple[str, bool]], n_true_claims: int) -> Dict[str, float]:
    """``pred_claims``: (claim, is_correct) pairs for claims the system STATED; ``n_true_claims``: all correct claims that exist."""
    tp = sum(1 for _, ok in pred_claims if ok)
    p = tp / len(pred_claims) if pred_claims else float("nan")
    r = tp / n_true_claims if n_true_claims else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else float("nan")
    return {"precision": p, "recall": r, "f1": f}


def selective_accuracy(confidence: Sequence[float], correct: Sequence[int], coverages: Sequence[float] = (1.0, 0.8, 0.6, 0.4)) -> Dict[float, float]:
    """Accuracy when answering only the top-``c`` fraction by confidence (abstaining on the rest)."""
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    order = np.argsort(-c, kind="stable")
    out = {}
    for cov in coverages:
        k = max(1, int(round(cov * len(c))))
        out[cov] = float(y[order[:k]].mean()) if len(c) else float("nan")
    return out


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    v = np.asarray([x for x in values if x == x], float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    r = np.random.default_rng(seed)
    means = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(n_boot)])
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 5000, seed: int = 0) -> Dict[str, float]:
    """Paired comparison of per-item scores. ``p_a_not_better`` ~ share of resamples where mean(a) <= mean(b)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    r = np.random.default_rng(seed)
    means = np.array([d[r.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    return {"mean_diff": float(d.mean()), "ci_low": float(np.quantile(means, 0.025)), "ci_high": float(np.quantile(means, 0.975)),
            "p_a_not_better": float((means <= 0).mean())}


def unavailable_metrics() -> Dict[str, str]:
    return {"SPICE": "not run: needs the Stanford SPICE jar and a Java parser model download",
            "BERTScore": "not run: needs a ~1.4 GB model download (huggingface.co is not reachable from the build sandbox)",
            "CLIPScore (reference-free)": "available through src.reliability_analyzer when CLIP can be loaded",
            "human evaluation": "needs raters: see scripts/human_eval.py (sheet generation + agreement statistics are implemented)"}
