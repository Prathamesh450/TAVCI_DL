import json
from pathlib import Path

import pytest
from PIL import Image

from src.claim_verifier import ClaimVerifier, InspectionContext
from src.output_formats import FORMATS, RenderInput, SIM_BANNER, collect, ing, novel_claims, plural, render, render_with_writer
from src.stubs import ScriptedVLM
from src.toolbox import Toolbox
from src.vision_types import (BBox, Claim, ClaimVerdict, Evidence, K_ACTION, K_ATTRIBUTE, K_COUNT, K_OBJECT, K_RELATION, K_SCENE,
                              K_TEXT, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED)


def V(c, status, broadened=None, sim=False, verified=True):
    ev = [Evidence("detector", "detector", 1, 0.6, "x", region=BBox(1, 2, 30, 40), simulated=sim)]
    return ClaimVerdict(c, status, verified, 0.7, 0.0, ev, "r", broadened)


def verdicts(sim=False):
    return [V(Claim("c1", "dog", K_OBJECT, "dog", "dog", importance="high"), SUPPORTED, sim=sim),
            V(Claim("c2", "brown", K_ATTRIBUTE, "dog", "brown"), SUPPORTED, sim=sim),
            V(Claim("c3", "run", K_ACTION, "dog", "run"), SUPPORTED, sim=sim),
            V(Claim("c4", "grass", K_OBJECT, "grass", "grass"), SUPPORTED, sim=sim),
            V(Claim("c5", "on", K_RELATION, "dog", "on", "grass"), SUPPORTED, sim=sim),
            V(Claim("c6", "katana", K_OBJECT, "katana", "katana"), PARTIAL, broadened="sword", sim=sim),
            V(Claim("c7", "frisbee", K_OBJECT, "frisbee", "frisbee"), UNCERTAIN, sim=sim),
            V(Claim("c8", "cat", K_OBJECT, "cat", "cat"), UNSUPPORTED, sim=sim),
            V(Claim("c9", "beach", K_SCENE, "scene", "beach"), SUPPORTED, sim=sim)]


def test_helpers():
    assert plural("man") == "men" and plural("box") == "boxes" and plural("city") == "cities"
    assert (ing("run"), ing("smile"), ing("hold")) == ("running", "smiling", "holding")


def test_only_supported_or_partial_claims_are_stated():
    inp = RenderInput(verdicts())
    for fmt in ("short", "detailed", "accessibility"):
        text = render(inp, fmt).lower()
        assert "frisbee" not in text and "cat" not in text.replace("katana", "")
    d = render(inp, "detailed")
    assert "brown dog" in d and "running" in d and "on the grass" in d and "sword" in d and "katana" not in d.lower()


def test_hedging_and_short_form_omit_unconfirmed_specifics():
    v = verdicts()
    v[5] = V(Claim("c6", "katana", K_OBJECT, "katana", "katana"), PARTIAL)          # partial, nothing broader known
    detailed = render(RenderInput(v), "detailed")
    assert "Partially supported details:" in detailed and "possibly" not in detailed
    assert "katana" not in render(RenderInput(v), "short")


def test_comprehensive_lists_unconfirmed_and_contradicted_separately():
    t = render(RenderInput(verdicts()), "comprehensive")
    assert "not confirmed" in t.lower() and "frisbee" in t and "Contradicted" in t and "cat" in t and "Limitations" in t


def test_technical_table_has_real_regions_only():
    t = render(RenderInput(verdicts()), "technical")
    assert "| c1 | object | dog | supported |" in t and "1,2,30,40" in t and "uncalibrated" in t
    assert "| c7 | object | frisbee | uncertain" in t


def test_accessibility_has_alt_text_under_limit_and_no_unverified_details():
    t = render(RenderInput(verdicts()), "accessibility")
    alt = t.split("\n\n")[0].replace("Alt text: ", "")
    assert len(alt) <= 125 and "image of" not in alt.lower() and "could not be confirmed" in t


def test_abstention_and_simulated_banner():
    t = render(RenderInput([V(Claim("c1", "dog", K_OBJECT, "dog", "dog"), UNCERTAIN, verified=False)]), "detailed")
    assert "could not confirm" in t
    assert SIM_BANNER in render(RenderInput(verdicts(sim=True)), "short") and SIM_BANNER not in render(RenderInput(verdicts()), "short")


def test_attribute_of_unstated_subject_is_dropped():
    v = [V(Claim("c1", "dog", K_OBJECT, "dog", "dog"), UNCERTAIN), V(Claim("c2", "brown", K_ATTRIBUTE, "dog", "brown"), SUPPORTED),
         V(Claim("c3", "tree", K_OBJECT, "tree", "tree"), SUPPORTED)]
    assert "brown" not in render(RenderInput(v), "detailed")


def test_novel_claim_detection():
    allowed = [v.claim for v in verdicts() if v.status in (SUPPORTED, PARTIAL)]
    assert novel_claims("A brown dog is running on the grass.", allowed) == []
    assert [c.value for c in novel_claims("A brown dog with a red frisbee.", allowed) if c.kind == K_OBJECT] == ["frisbee"]
    assert novel_claims("A black dog.", allowed) and novel_claims("A dog flying.", allowed)


def test_writer_is_accepted_only_if_it_adds_nothing():
    inp = RenderInput(verdicts())
    good = Toolbox(generator=ScriptedVLM("w", "w", default="A brown dog runs on the grass."))
    text, audit = render_with_writer(inp, "detailed", good)
    assert audit["used_writer"] and "brown dog" in text
    bad = Toolbox(generator=ScriptedVLM("w", "w", default="A brown dog chasing a red frisbee on the grass."))
    text, audit = render_with_writer(inp, "detailed", bad)
    assert not audit["used_writer"] and "frisbee" not in text and audit["novel"]
    assert good.generator.calls[0][1] == (0, 0)                      # the writer never receives an image


def test_selected_caption_and_evidence_are_separate_in_every_format():
    fixture = json.loads((Path(__file__).parent / "data" / "enhancement_selection_regression.json").read_text(encoding="utf-8"))
    caption = fixture["selected_caption"]
    inp = RenderInput(verdicts(), selected_caption=caption, selected_candidate=fixture["selected"],
                      selection_reason="evidence-supported preference; no human comparison was performed",
                      verification={"level": "model_free_only", "statement": "No independent verifier was available."},
                      models={"generator": {"model_id": "local-qwen", "kind": "llama_cpp"}})
    for fmt in FORMATS:
        text = render(inp, fmt)
        assert caption in text
        assert "brightness_contrast" in text and "local-qwen" in text
        assert "No independent verifier was available" in text
        assert "unverified model-generated draft" in text
        assert "Evidence assessment" in text and "Evidence-grounded description" in text
        assert "Supported: 6" in text
        assert "Uncertain / unverified: 1" in text
        assert text.casefold().count("no independent verifier was available") == 1
    comprehensive = render(inp, "comprehensive")
    assert "Mentioned by the first-pass description but not confirmed" in comprehensive


def test_writer_does_not_replace_selected_raw_candidate_caption():
    caption = "The candidate caption preserves a complete original sentence."
    inp = RenderInput(verdicts(), selected_caption=caption, selected_candidate="gamma")
    writer = Toolbox(generator=ScriptedVLM("writer", "writer", default="A brown dog."))
    text, audit = render_with_writer(inp, "detailed", writer)
    assert caption in text and not audit["used_writer"] and not writer.generator.calls


def test_unavailable_verifier_keeps_caption_and_reports_all_uncertainty():
    caption = "A group of illustrated characters in a comic scene, with dialogue and several distinct actions."
    rows = [V(Claim("c1", "a character", K_OBJECT, "character", "character"), SUPPORTED)]
    rows += [V(Claim(f"c{i}", f"detail {i}", K_OBJECT, f"detail{i}", f"detail{i}"), UNCERTAIN, verified=False)
             for i in range(2, 22)]
    rows += [V(Claim("c22", "an unsupported detail", K_OBJECT, "unsupported", "unsupported"), UNSUPPORTED)]
    text = render(RenderInput(rows, selected_caption=caption, selected_candidate="brightness_contrast",
                              verification={"level": "model_free_only", "statement": "SmolVLM unavailable due to host RAM preflight."}),
                  "comprehensive")
    assert caption in text
    assert "unverified model-generated draft" in text
    assert "Supported: 1" in text and "Uncertain / unverified: 20" in text and "Contradicted: 1" in text
    assert "SmolVLM unavailable due to host RAM preflight." in text
