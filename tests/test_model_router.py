import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.model_router import (MODES, AnalysisSignals, ConfidenceCalibrator, decide_next, expected_calibration_error, get_mode,
                              heuristic_category, pav, route_task)
from src.stubs import ScriptedVLM
from src.toolbox import Toolbox


def test_modes_are_ordered_by_effort():
    f, b, d = (get_mode(m) for m in ("fast", "balanced", "deep"))
    assert f.max_calls < b.max_calls < d.max_calls and f.max_regions == 0 and d.second_opinion and not f.ground
    with pytest.raises(ValueError):
        get_mode("turbo")


def test_pav_is_monotone_and_minimal():
    out = pav([1, 0, 1, 0, 1, 1])
    assert all(a <= b + 1e-12 for a, b in zip(out, out[1:]))
    assert pav([0, 0, 1, 1]) == [0, 0, 1, 1]
    assert pav([1, 0]) == [0.5, 0.5]


def test_calibrator_refuses_to_guess_until_fitted_and_improves_ece():
    cal = ConfidenceCalibrator(min_samples=50)
    assert cal.predict(0.7) is None
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, 400)
    correct = (rng.uniform(0, 1, 400) < scores ** 2).astype(int)          # true P(correct) = score^2: the raw score is overconfident
    raw_ece = expected_calibration_error(scores, correct)
    cal.fit(scores, correct)
    assert cal.fitted and 0.0 <= cal.predict(0.9) <= 1.0 and cal.predict(0.9) > cal.predict(0.2)
    assert cal.ece(scores, correct) < raw_ece


def test_calibrator_roundtrip(tmp_path):
    cal = ConfidenceCalibrator(min_samples=4).fit([0.1, 0.4, 0.6, 0.9], [0, 0, 1, 1])
    p = tmp_path / "c.json"
    cal.save(str(p))
    assert ConfidenceCalibrator.load(str(p)).predict(0.5) == pytest.approx(cal.predict(0.5))


def test_task_routing_heuristics_and_user_hint_and_model():
    doc = Image.new("RGB", (300, 300), "white")
    ImageDraw.Draw(doc).line([(10, 10), (290, 10)], fill="black", width=2)
    photo = Image.effect_noise((300, 300), 90).convert("RGB")
    assert heuristic_category(doc).category == "document" and heuristic_category(photo).category == "photo"
    assert heuristic_category(doc).confidence == "low"
    assert route_task(photo, None, "chart").source == "user"
    tb = Toolbox(generator=ScriptedVLM("g", "g", default="Chart."))
    r = route_task(photo, tb)
    assert (r.category, r.source, r.specialist) == ("chart", "model", "chart")
    tb2 = Toolbox(generator=ScriptedVLM("g", "g", default="banana"))
    assert route_task(photo, tb2).source == "heuristic"


def test_decide_next_rules():
    base = dict(n_claims=10, n_supported=8, n_unsupported=0, n_unsupported_important=0, n_unverified=1)
    assert decide_next(AnalysisSignals(**base)).action == "accept"
    esc = decide_next(AnalysisSignals(**{**base, "n_unsupported_important": 1}, calls_left=10))
    assert esc.action == "escalate" and esc.reasons
    assert decide_next(AnalysisSignals(**{**base, "n_unsupported_important": 1}, mode="deep")).action == "accept"
    ab = decide_next(AnalysisSignals(n_claims=10, n_supported=0, n_unsupported=0, n_unsupported_important=0, n_unverified=9, mode="deep"))
    assert ab.action == "abstain"
