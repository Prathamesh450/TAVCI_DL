"""Open-world handling. SYNTHETIC images and SCRIPTED models: these tests check logic, not recognition ability of any real model."""
import pytest
from PIL import Image, ImageDraw

from src.grounding import GENERIC_VOCAB
from src.open_world import (UNIDENTIFIED, clip_applicable, describe_regions, in_vocab, is_prompted, mark_prompted, novel_terms,
                            propose_regions, unexplained)
from src.stubs import ScriptedGrounder, ScriptedVLM
from src.toolbox import Toolbox
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
from src.usage import UsageTracker
from src.vision_types import BBox, Detection, SUPPORTED


def scene(objs, bg=(200, 200, 190), size=(400, 300)):
    im = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(im)
    for kind, xy, col in objs:
        (d.ellipse if kind == "ellipse" else d.rectangle if kind == "rect" else d.polygon)(xy, fill=col)
    return im


# ------------------------------------------------------------------ vocabulary
def test_novel_terms_and_vocab_membership():
    assert novel_terms(["car", "Pangolin", "dogs", "axolotl", "pangolin"], GENERIC_VOCAB) == ["pangolin", "axolotl"]
    assert in_vocab("dogs", GENERIC_VOCAB) and not in_vocab("axolotl", GENERIC_VOCAB)
    assert clip_applicable("car", GENERIC_VOCAB) and not clip_applicable("axolotl", GENERIC_VOCAB)


# ------------------------------------------------------------------ class-agnostic proposals
def test_proposals_find_unfamiliar_shapes_without_naming_them():
    im = scene([("ellipse", [60, 150, 180, 250], (90, 40, 120)), ("poly", [(250, 60), (330, 100), (300, 200), (240, 160)], (20, 120, 60))])
    ps = propose_regions(im)
    assert len(ps) >= 2 and all(p.label == UNIDENTIFIED for p in ps)               # never a class name
    assert any(p.box.x0 < 100 < p.box.x1 and p.box.y0 < 200 < p.box.y1 for p in ps)
    assert any(p.box.x0 < 290 < p.box.x1 and p.box.y0 < 130 < p.box.y1 for p in ps)


def test_blank_image_gives_no_proposals():
    assert propose_regions(scene([])) == []


def test_unexplained_drops_regions_covered_by_a_known_box():
    a = Detection(UNIDENTIFIED, BBox(10, 10, 100, 100), 0.8, "proposal:opencv")
    b = Detection(UNIDENTIFIED, BBox(200, 200, 300, 280), 0.6, "proposal:opencv")
    out = unexplained([a, b], [BBox(5, 5, 110, 110)])
    assert out == [b]


def test_describe_regions_never_forces_a_label():
    r = Detection(UNIDENTIFIED, BBox(0, 0, 10, 10), 0.5, "proposal:opencv")
    d = describe_regions([r, r, r], {0: "unclear", 1: "a small ceramic figurine"})
    assert d[0]["verifier_name"] is None and d[0]["status"] == "unidentified"
    assert d[1]["verifier_name"] == "a small ceramic figurine" and "unconfirmed" in d[1]["status"]
    assert d[2]["verifier_name"] is None and all(x["label"] == UNIDENTIFIED for x in d)


# ------------------------------------------------------------------ pipeline behaviour (scripted)
class PromptAwareGrounder(ScriptedGrounder):
    """Like a text-conditioned detector: returns a box for ANY word it is asked about (the over-confirming behaviour we guard against)."""

    def __init__(self):
        super().__init__([])
        self.asked = []

    def detect(self, image, queries=None, max_detections=50):
        qs = list(queries or [])
        self.asked.append(qs)
        if qs and qs != list(GENERIC_VOCAB):
            return [Detection(q, BBox(60, 150, 180, 250), 0.9, "owlv2", True, "detector:owlv2") for q in qs]
        return []


def _run(verifier_rules, caption="A pangolin sits on the ground."):
    im = scene([("ellipse", [60, 150, 180, 250], (90, 40, 120)), ("poly", [(250, 60), (330, 100), (300, 200), (240, 160)], (20, 120, 60))])
    g = PromptAwareGrounder()
    ver = ScriptedVLM("other-ver", "llava", rules=verifier_rules) if verifier_rules is not None else None
    tb = Toolbox(generator=ScriptedVLM("gen", "qwen", default=caption), verifier=ver, grounder=g, usage=UsageTracker())
    return UnderstandingPipeline(tb, UnderstandingConfig(mode="balanced")).run(im), g


def test_novel_word_is_queried_but_prompted_detection_alone_is_not_enough():
    r, g = _run(None)                                                    # no independent verifier
    assert any("pangolin" in q for q in g.asked[1:])                  # asked for the unfamiliar word after the generic pass
    v = next(v for v in r.candidates["original"].verdicts if v.claim.value == "pangolin")
    assert v.status != SUPPORTED                                       # prompted detector confirmation is weaker than one blind opinion
    assert any(is_prompted(d) for d in r.detections)
    assert "pangolin" in r.open_world["novel_terms_queried"]


def test_blind_independent_confirmation_upgrades_the_novel_word_and_wrong_names_do_not():
    ok, _ = _run([(r"main object in this image\?", "a pangolin"), (r"What can be seen", "pangolin, ground")])
    v = next(v for v in ok.candidates["original"].verdicts if v.claim.value == "pangolin")
    assert v.status == SUPPORTED
    bad, _ = _run([(r"main object in this image\?", "a purple stone"), (r"What can be seen", "stone, ground")])
    v2 = next(v for v in bad.candidates["original"].verdicts if v.claim.value == "pangolin")
    assert v2.status != SUPPORTED


def test_unexplained_region_is_reported_and_left_unidentified_without_a_verifier():
    r, _ = _run(None)
    regs = r.open_world["unexplained_regions"]
    assert regs and all(x["label"] == UNIDENTIFIED and x["verifier_name"] is None for x in regs)


def test_unexplained_region_named_blind_by_independent_verifier_is_flagged_unconfirmed():
    r, _ = _run([(r"main object in this image\?", "a green leaf"), (r"What can be seen", "leaf")], caption="A purple pebble on the ground.")
    named = [x for x in r.open_world["unexplained_regions"] if x["verifier_name"]]
    assert named and all("unconfirmed" in x["status"] for x in named)


def test_clip_is_withheld_for_out_of_vocabulary_words():
    class Clip:
        name = "fake"

        def embed_image(self, im):
            import numpy as np
            return np.ones(4) / 2

        def text_cosines(self, e, texts):
            import numpy as np
            c = np.full(len(texts), 0.1)
            c[0] = 0.9                                                 # would look "specifically supported" for any word
            return c

    im = scene([("ellipse", [60, 150, 180, 250], (90, 40, 120))])
    tb = Toolbox(generator=ScriptedVLM("gen", "qwen", default="An axolotl in the water."), grounder=None, clip=Clip(), usage=UsageTracker())
    r = UnderstandingPipeline(tb, UnderstandingConfig(mode="balanced")).run(im)
    v = next(v for v in r.candidates["original"].verdicts if v.claim.value == "axolotl")
    assert all(e.kind != "clip" for e in v.evidence)
    assert any("CLIP evidence withheld" in n for n in r.notes)
