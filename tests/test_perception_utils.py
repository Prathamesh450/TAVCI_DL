"""Lexical matching, grounding helpers, specialists' validators and multi-scale planning (no model weights)."""
import json

import numpy as np
import pytest
from PIL import Image, ImageDraw

from src.grounding import GENERIC_VOCAB, VLMGrounder, nms, sane_box, spatial_relation
from src.multiscale import crop_with_context, detail_score, plan_views, tile_boxes, visual_complexity
from src.specialists import (ValidationReport, fuzzy_in, reading_order, run_extractor, table_to_markdown, trend_of,
                             validate_chart, validate_diagram, validate_table, OCRLine, VLMOCREngine)
from src.stubs import ScriptedVLM
from src.text_matching import TextMatcher, color_family, color_shares, hypernym_chain, lemma, synonyms
from src.vision_types import BBox, Detection

M = TextMatcher()


# ----------------------------------------------------------------- text matching
def test_lemma_and_synonyms():
    assert [lemma(w) for w in ("dogs", "running", "smiling", "riding", "women")] == ["dog", "run", "smile", "ride", "woman"]
    assert "smartphone" in synonyms("phone")


def test_specific_answer_confirms_general_claim_but_not_vice_versa():
    assert M.agreement("sword", "a katana") >= 0.9          # the answer is more specific: it entails the claim
    assert M.agreement("katana", "a sword") == 0.5          # the answer is broader: does NOT confirm the specific word
    assert M.agreement("katana", "a weapon") == 0.5
    assert M.agreement("sedan", "car") < 0.9 <= M.agreement("car", "sedan")


def test_conflicts_and_unclear():
    assert M.conflicts("sword", "a baguette")
    assert not M.conflicts("sword", "unclear")
    assert not M.conflicts("katana", "a sword")


def test_hypernyms():
    assert hypernym_chain("katana")[:2] == ["sword", "blade"]


def test_colour_naming_from_pixels():
    img = Image.new("RGB", (64, 64), (200, 20, 20))
    sh = color_shares(img)
    assert next(iter(sh)) == "red" and sh["red"] > 0.9
    assert color_family("crimson") == "red" and color_family("dog") is None


# ----------------------------------------------------------------- grounding
def test_nms_and_sane_box():
    a = Detection("dog", BBox(0, 0, 100, 100), 0.9)
    b = Detection("dog", BBox(5, 5, 100, 100), 0.5)
    c = Detection("cat", BBox(5, 5, 100, 100), 0.4)
    kept = nms([a, b, c])
    assert a in kept and b not in kept and c in kept
    assert not sane_box(BBox(10, 10, 10, 10), 100, 100) and sane_box(BBox(10, 10, 60, 60), 100, 100)


def test_spatial_relations():
    left, right = BBox(0, 100, 80, 200), BBox(200, 100, 300, 200)
    assert spatial_relation(left, right)["left of"] and not spatial_relation(left, right)["right of"]
    top, bottom = BBox(100, 0, 200, 90), BBox(100, 100, 200, 200)
    assert spatial_relation(top, bottom)["above"]


def test_vlm_grounder_rejects_bad_boxes_and_marks_simulated():
    reply = json.dumps([{"label": "Dog", "box": [100, 100, 500, 600]}, {"label": "ghost", "box": [10, 10, 10, 10]},
                        {"label": "x", "box": "oops"}])
    g = VLMGrounder(ScriptedVLM("g", "qwen", rules=[(r"Locate", reply)]))
    dets = g.detect(Image.new("RGB", (200, 100)), ["dog"])
    assert [d.label for d in dets] == ["dog"] and dets[0].simulated
    assert dets[0].box == BBox(20, 10, 100, 60)            # 0-1000 normalised -> original pixels
    assert g.family == "vlm:qwen" and len(GENERIC_VOCAB) > 30


# ----------------------------------------------------------------- specialists
def test_trend_of():
    assert trend_of([1, 2, 3, 4]) == "increasing" and trend_of([4, 3, 2, 1]) == "decreasing"
    assert trend_of([5, 5.01, 5, 5.02]) == "flat" and trend_of([1, 5, 1, 5, 2]) == "mixed"


def test_chart_validator_catches_wrong_trend_and_unprinted_numbers():
    data = {"title": "Sales", "series": [{"name": "A", "points": [{"x": "1", "y": 10}, {"x": "2", "y": 20}, {"x": "3", "y": 30}]}],
            "stated_trend": "decreasing"}
    rep = validate_chart(data, "Sales 10 20")
    st = {c.field: c.status for c in rep.checks}
    assert st["trend[A]"] == "conflict" and st["title"] == "confirmed"
    assert [c.status for c in rep.checks if c.field.startswith("value")] == ["confirmed", "confirmed", "unconfirmed"]
    assert all(c.status in ("unchecked", "conflict") for c in validate_chart(data, None).checks if c.field != "trend[A]")


def test_diagram_validator_flags_dangling_edges():
    rep = validate_diagram({"nodes": [{"id": "a", "label": "Start"}], "edges": [{"from": "a", "to": "b"}]}, None)
    assert any(c.field == "edge" and c.status == "conflict" for c in rep.checks)


def test_table_validator_and_markdown():
    data = {"header": ["a", "b"], "rows": [["1", "2"], ["3"]]}
    assert any(c.field == "shape" and c.status == "conflict" for c in validate_table(data, None).checks)
    assert table_to_markdown({"header": ["a"], "rows": [["1"]]}).startswith("|")


def test_extractor_handles_garbage_and_good_json():
    img = Image.new("RGB", (50, 50))
    bad = run_extractor("table", img, ScriptedVLM(default="not json"), None)
    assert bad.parse_ok is False
    good = run_extractor("table", img, ScriptedVLM(default='{"header":["a"],"rows":[["1"]]}'), "a 1")
    assert good.parse_ok and good.validation.confirmed_fraction == 1.0


def test_fuzzy_and_reading_order():
    assert fuzzy_in("STOP", "a red sign: stop ahead") and fuzzy_in("recieve", "please receive it") and not fuzzy_in("yield", "stop")
    lines = [OCRLine("second", BBox(0, 50, 40, 70)), OCRLine("first", BBox(0, 0, 40, 20))]
    assert [l.text for l in reading_order(lines)] == ["first", "second"]


def test_vlm_ocr_marks_dependence_on_generator_family():
    eng = VLMOCREngine(ScriptedVLM("o", "gemini", default="HELLO"), generator_family="gemini")
    r = eng.read(Image.new("RGB", (30, 30)))
    assert r.independent_of_generator is False and r.simulated


# ----------------------------------------------------------------- multiscale
def test_tiles_cover_large_images():
    boxes = tile_boxes(3000, 2000, 1024)
    assert all(b.width <= 1024 and b.height <= 1024 for b in boxes)
    assert min(b.x0 for b in boxes) == 0 and max(b.x1 for b in boxes) == 3000 and max(b.y1 for b in boxes) == 2000
    assert tile_boxes(500, 400) == [BBox(0, 0, 500, 400)]


def test_crop_with_context_enlarges_small_regions_and_maps_back():
    img = Image.new("RGB", (800, 600), (10, 10, 10))
    crop, actual = crop_with_context(img, BBox(100, 100, 130, 125))
    assert min(crop.size) >= 224 and actual.width >= 30 and actual.x0 <= 100 and actual.x1 >= 130


def test_plan_views_is_capped_and_deterministic():
    img = Image.effect_noise((3200, 2400), 60).convert("RGB")
    dets = [Detection(f"o{i}", BBox(50 + 60 * i, 50, 70 + 60 * i, 70), 0.9) for i in range(10)]
    a = plan_views(img, detections=dets, max_regions=3, max_tiles=2)
    b = plan_views(img, detections=dets, max_regions=3, max_tiles=2)
    assert [v.id for v in a] == [v.id for v in b]
    assert sum(v.kind == "region" for v in a) <= 3 and sum(v.kind == "tile" for v in a) <= 2
    assert a[0].kind == "global" and a[0].box == BBox(0, 0, 3200, 2400)


def test_small_image_gets_only_global_view_and_complexity_ranks():
    flat = Image.new("RGB", (300, 200), (128, 128, 128))
    noisy = Image.effect_noise((300, 200), 80).convert("RGB")
    assert [v.kind for v in plan_views(flat)] == ["global"]
    assert visual_complexity(noisy) > visual_complexity(flat)
    assert detail_score(noisy, BBox(0, 0, 100, 100)) > detail_score(flat, BBox(0, 0, 100, 100))
