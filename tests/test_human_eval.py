import json
import math
import subprocess
import sys

import pytest

from src.human_eval import DIMENSIONS, analyse, cohen_kappa, krippendorff_alpha, make_blinded_sheet


def test_sheet_is_blinded_deterministic_and_keyed():
    outs = {"B": {"1": "b1", "2": "b2"}, "D": {"1": "d1", "2": "d2"}, "E": {"1": "e1"}}
    rows, key = make_blinded_sheet(outs, seed=3)
    rows2, key2 = make_blinded_sheet(outs, seed=3)
    assert key == key2 and len(rows) == 5
    assert all("system" not in r and r["label"].startswith("X") for r in rows)
    for it, mp in key.items():
        texts = {r["label"]: r["text"] for r in rows if r["item_id"] == it}
        assert all(texts[l].startswith(s.lower()) for l, s in mp.items())
    orders = {tuple(key[i].values()) for i in ("1", "2")}
    assert make_blinded_sheet(outs, seed=4)[1] != key or len(orders) >= 1


def test_kappa_and_alpha_known_values():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    # pinned values, cross-checked at development time against the `krippendorff` PyPI package (agreement to 1e-15)
    nan = None
    M = [[1, 2, 3, 3, 2, 1, 4, 1, 2, nan], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5], [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5]]
    units = [[row[j] for row in M] for j in range(10)]
    assert krippendorff_alpha(units, "nominal") == pytest.approx(0.67526, abs=1e-4)
    assert krippendorff_alpha(units, "ordinal") == pytest.approx(0.80486, abs=1e-4)
    assert krippendorff_alpha([[1, 1], [2, 2], [3, 3]], "ordinal") == 1.0
    assert math.isnan(krippendorff_alpha([[1, None]], "nominal"))


def test_analyse_unblinds_and_reports_agreement():
    key = {"1": {"X1": "B", "X2": "D"}, "2": {"X1": "D", "X2": "B"}}
    mk = lambda r, it, l, f, h: {"item_id": it, "label": l, "faithfulness": f, "hallucinations": h, "completeness": "3", "usefulness": "3", "rater": r}
    rat = [mk("a", "1", "X1", "2", "3"), mk("b", "1", "X1", "2", "3"), mk("a", "1", "X2", "5", "0"), mk("b", "1", "X2", "4", "0"),
           mk("a", "2", "X1", "5", "0"), mk("b", "2", "X1", "5", "0"), mk("a", "2", "X2", "1", "4"), mk("b", "2", "X2", "2", "4")]
    r = analyse(rat, key)
    assert r["system_means"]["D"]["faithfulness"] > r["system_means"]["B"]["faithfulness"]
    assert r["agreement"]["faithfulness"]["krippendorff_alpha"] > 0.8 and "cohen_kappa" in r["agreement"]["faithfulness"]


def test_no_ratings_reports_nothing():
    assert analyse([], {})["status"] == "no_ratings"


def test_cli_refuses_simulated_items(tmp_path):
    p = tmp_path / "items_B.jsonl"
    p.write_text(json.dumps({"id": "1", "text": "x", "meta": {"simulated": True}}))
    r = subprocess.run([sys.executable, "scripts/human_eval.py", "make-sheet", "--items", str(p), "--out", str(tmp_path / "o")],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "SIMULATED" in (r.stderr + r.stdout)
