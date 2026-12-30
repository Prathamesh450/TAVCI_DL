"""Blinded human evaluation: sheet generation, key handling and inter-rater agreement.

Raters see, per image, the outputs of all systems under random labels (``X1``, ``X2``, ...). The label->system key is
written to a SEPARATE file that raters never receive. Nothing here simulates raters: with no completed ratings the
analysis functions return nothing.

Agreement: Cohen's kappa (two raters, nominal) and Krippendorff's alpha (any number of raters, missing data allowed;
nominal or ordinal metric). Low agreement means the ratings should not be trusted, whatever the means say.
"""
from __future__ import annotations

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DIMENSIONS = {
    "faithfulness": "1-5: everything stated is visible in the image (5 = nothing stated is wrong or invented)",
    "hallucinations": "integer >= 0: how many stated details are NOT in the image (objects, colours, text, relations)",
    "completeness": "1-5: how much of what matters in the image is covered",
    "usefulness": "1-5: would this description serve someone who cannot see the image",
}


def make_blinded_sheet(outputs: Mapping[str, Mapping[str, str]], seed: int = 0) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, str]]]:
    """``outputs[system][item_id] -> text``. Returns (rater rows, key). Label order is shuffled independently per item."""
    systems = sorted(outputs)
    items = sorted({i for s in systems for i in outputs[s]})
    rng = random.Random(seed)
    rows, key = [], {}
    for it in items:
        present = [s for s in systems if it in outputs[s] and outputs[s][it].strip()]
        order = present[:]
        rng.shuffle(order)
        key[it] = {}
        for n, s in enumerate(order, 1):
            label = f"X{n}"
            key[it][label] = s
            rows.append({"item_id": it, "label": label, "text": outputs[s][it], **{d: "" for d in DIMENSIONS}, "rater": ""})
    return rows, key


def write_sheet(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["item_id", "label", "text"])
        w.writeheader()
        w.writerows(rows)


def load_ratings(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    out = []
    for p in paths:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if any(str(r.get(d, "")).strip() for d in DIMENSIONS):
                    out.append(r)
    return out


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1.0 else (po - pe) / (1 - pe)


def krippendorff_alpha(data: Sequence[Sequence[Optional[float]]], metric: str = "ordinal") -> float:
    """``data[unit][rater]`` with ``None`` for missing. ``metric``: 'nominal' | 'interval' | 'ordinal'."""
    units = [[v for v in u if v is not None] for u in data]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    values = sorted({v for u in units for v in u})
    idx = {v: i for i, v in enumerate(values)}
    k = len(values)
    o = np.zeros((k, k))
    for u in units:
        m = len(u)
        for i, x in enumerate(u):
            for j, y in enumerate(u):
                if i != j:
                    o[idx[x], idx[y]] += 1.0 / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return float("nan")

    def delta(i: int, j: int) -> float:
        if metric == "nominal":
            return float(i != j)
        if metric == "interval":
            return (values[i] - values[j]) ** 2
        s = n_c[min(i, j):max(i, j) + 1].sum() - (n_c[i] + n_c[j]) / 2.0
        return s ** 2

    d_o = sum(o[i, j] * delta(i, j) for i in range(k) for j in range(k)) / n
    d_e = sum(n_c[i] * n_c[j] * delta(i, j) for i in range(k) for j in range(k)) / (n * (n - 1))
    return 1.0 if d_e == 0 else 1.0 - d_o / d_e


def analyse(ratings: Sequence[Mapping[str, Any]], key: Mapping[str, Mapping[str, str]]) -> Dict[str, Any]:
    """Unblind and summarise ratings. Returns system means per dimension and rater agreement per dimension."""
    if not ratings:
        return {"status": "no_ratings", "note": "no completed rating sheets were provided; nothing is reported"}
    by = defaultdict(lambda: defaultdict(list))                       # system -> dim -> [values]
    units = defaultdict(lambda: defaultdict(dict))                   # dim -> (item,label) -> rater -> value
    for r in ratings:
        sysname = key.get(r["item_id"], {}).get(r["label"])
        if sysname is None:
            continue
        for d in DIMENSIONS:
            v = str(r.get(d, "")).strip()
            if v == "":
                continue
            by[sysname][d].append(float(v))
            units[d][(r["item_id"], r["label"])][r.get("rater", "r?")] = float(v)
    raters = sorted({r.get("rater", "r?") for r in ratings})
    agree: Dict[str, Any] = {}
    for d in DIMENSIONS:
        mat = [[u.get(rt) for rt in raters] for u in units[d].values()]
        agree[d] = {"krippendorff_alpha": krippendorff_alpha(mat, "ordinal" if d != "hallucinations" else "interval"),
                    "n_units": len(mat)}
        if len(raters) == 2:
            pairs = [(u.get(raters[0]), u.get(raters[1])) for u in units[d].values() if raters[0] in u and raters[1] in u]
            agree[d]["cohen_kappa"] = cohen_kappa([p[0] for p in pairs], [p[1] for p in pairs])
    means = {s: {d: float(np.mean(v)) for d, v in dims.items()} for s, dims in by.items()}
    return {"status": "ok", "raters": raters, "system_means": means, "agreement": agree,
            "caution": "alpha < 0.667 means the ratings are too inconsistent for firm conclusions"}
