"""Pipeline + ResidencyManager: with a FAKE memory backend and scripted models that pretend to hold weights.

Checks the memory *policy* actually governs the pipeline: one large model resident at a time, each model loaded the minimum
number of times (phase order grounder -> generator -> verifier), unload frees memory, and the verification level reported never
overstates what was configured. No real model or GPU is involved (that is scripts/smoke_test_local.py on the laptop).
"""
import pytest
from PIL import Image, ImageDraw

from src.gpu_memory import GB, InsufficientMemory, MemoryMonitor, MemoryPolicy, ResidencyManager
from src.stubs import ScriptedGrounder, ScriptedVLM
from src.toolbox import Toolbox
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
from src.usage import UsageTracker
from src.vision_types import BBox, Detection
from tests.test_gpu_memory import FakeBackend


class LocalScripted(ScriptedVLM):
    """Scripted VLM that behaves like a local-weight model for residency purposes."""
    local = True

    def __init__(self, backend, gb, loads, *a, **kw):
        super().__init__(*a, **kw)
        self._b, self._gb, self._loads, self.is_loaded = backend, gb, loads, False
        self.device_hint = "cuda"

    def estimate_vram_gb(self):
        return self._gb

    def _ensure(self):
        if not self.is_loaded:
            self.is_loaded = True
            self._b.add(self._gb)
            self._loads.append(("load", self.model_id))

    def _generate(self, *a, **kw):
        self._ensure()
        assert self.is_loaded, "used while unloaded"
        return super()._generate(*a, **kw)

    def unload(self):
        if self.is_loaded:
            self.is_loaded = False
            self._b.used -= self._gb
            self._loads.append(("unload", self.model_id))


class LocalGrounder(ScriptedGrounder):
    local = True

    def __init__(self, backend, gb, loads, dets):
        super().__init__(dets)
        self._b, self._gb, self._loads, self.is_loaded = backend, gb, loads, False
        self.device_hint = "cuda"

    def estimate_vram_gb(self):
        return self._gb

    def detect(self, *a, **kw):
        if not self.is_loaded:
            self.is_loaded = True
            self._b.add(self._gb)
            self._loads.append(("load", "grounder"))
        return super().detect(*a, **kw)

    def unload(self):
        if self.is_loaded:
            self.is_loaded = False
            self._b.used -= self._gb
            self._loads.append(("unload", "grounder"))


@pytest.fixture
def img():
    im = Image.new("RGB", (400, 300), (90, 140, 90))
    ImageDraw.Draw(im).rectangle([40, 120, 180, 220], fill=(200, 30, 30))
    return im


def _tb(backend, loads, gen_gb=3.5, ver_gb=3.8, ground_gb=1.7, verifier=True, same_family=False):
    gen = LocalScripted(backend, gen_gb, loads, "qwen-gen", "qwen", default="A red car on the grass.")
    v = None
    if verifier:
        v = LocalScripted(backend, ver_gb, loads, "other-ver", "qwen" if same_family else "llava",
                          rules=[(r"What can be seen", "car, grass"), (r"main object in this image\?", "a red car"), (r"colour", "red")])
    g = LocalGrounder(backend, ground_gb, loads, [Detection("car", BBox(40, 120, 181, 221), 0.7, "owlv2", True, "detector:owlv2")])
    res = ResidencyManager(MemoryPolicy(), MemoryMonitor(backend))
    return Toolbox(generator=gen, verifier=v, grounder=g, usage=UsageTracker(), residency=res)


def test_never_two_large_models_in_vram_and_minimal_loads(img):
    b = FakeBackend(8.0)
    loads = []
    tb = _tb(b, loads)
    r = UnderstandingPipeline(tb, UnderstandingConfig(mode="balanced")).run(img)
    assert b.peak <= 3.9 + 1e-9, f"peak {b.peak} GB: more than one large model was resident"
    order = [m for k, m in loads if k == "load"]
    assert order == ["grounder", "qwen-gen", "other-ver"], order            # phase order, each loaded exactly once
    assert r.memory and r.memory["resident"] == ["scripted:other-ver"]


def test_release_all_frees_everything(img):
    b = FakeBackend(8.0)
    tb = _tb(b, [])
    UnderstandingPipeline(tb, UnderstandingConfig(mode="balanced")).run(img)
    tb.release_all()
    assert b.used == pytest.approx(0.0) and tb.residency.resident_names() == []


def test_model_too_big_for_the_budget_is_refused_not_loaded(img):
    b = FakeBackend(8.0)
    loads = []
    tb = _tb(b, loads, gen_gb=7.9)
    with pytest.raises(InsufficientMemory, match="needs about 7.9 GB"):
        UnderstandingPipeline(tb, UnderstandingConfig(mode="fast")).run(img)
    assert not any(k == "load" and m == "qwen-gen" for k, m in loads)       # never loaded
    assert b.used <= 1.7 + 1e-9


def test_verification_level_is_reported_honestly(img):
    b = FakeBackend(8.0)
    none = UnderstandingPipeline(_tb(b, [], verifier=False), UnderstandingConfig(mode="balanced")).run(img)
    assert none.verification["level"] == "model_free_only" and none.verification["independent_verifier"] is None
    assert any("No independent verifier" in c for c in none.outputs["technical"].splitlines() + none.notes) or \
        "No independent verifier" in none.verification["statement"]
    same = UnderstandingPipeline(_tb(FakeBackend(8.0), [], same_family=True), UnderstandingConfig(mode="balanced")).run(img)
    assert same.verification["level"] == "model_free_only" and "SAME family" in same.verification["statement"]
    indep = UnderstandingPipeline(_tb(FakeBackend(8.0), []), UnderstandingConfig(mode="balanced")).run(img)
    assert indep.verification["level"] == "independent_vlm" and indep.verification["independent_verifier"] == "other-ver"
    assert "does not remove" in indep.verification["statement"]
    assert _tb(FakeBackend(8.0), []).verification_level(False)["level"] == "none"


def test_explicit_cross_verification_is_loaded_after_selection_and_unloads_generator(img):
    import json

    backend = FakeBackend(8.0)
    loads = []
    original_pixel = img.getpixel((0, 0))
    generator = LocalScripted(backend, 3.5, loads, "qwen-gen", "qwen", rules=[
        (r"Describe this image", lambda images, prompt:
         "A red car on grass." if images[0].getpixel((0, 0)) == original_pixel
         else "A red car on grass beside a blue box.")])
    verifier = LocalScripted(backend, 3.8, loads, "other-ver", "smolvlm", rules=[
        (r"You are assessing one visual claim",
         json.dumps({"verdict": "ambiguous", "visible_evidence": "a shape is visible",
                     "explanation": "scripted target response", "limitations": "test double"}))])
    verifier.registry_key = "smolvlm"
    grounder = LocalGrounder(backend, 1.7, loads, [
        Detection("car", BBox(40, 120, 181, 221), 0.7, "owlv2", True, "detector:owlv2")])
    toolbox = Toolbox(generator=generator, verifier=verifier, grounder=grounder,
                      usage=UsageTracker(max_calls=30),
                      residency=ResidencyManager(MemoryPolicy(), MemoryMonitor(backend)))
    toolbox.verification_strategy = "cross_model"
    toolbox.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
    config = UnderstandingConfig(mode="balanced", enable_enhancement=False, enable_tavci=True,
        tavci_transformations=("gamma",), tavci_targeted_claim_limit=1,
        targeted_inspection_call_budget=1, tavci_candidate_extra_call_budget=4,
        verification_strategy="cross_model", verification_model_id="smolvlm")
    result = UnderstandingPipeline(toolbox, config).run(img)
    assert result.tavci["targeted_inspections"]
    assert all("You are assessing one visual claim" in prompt for prompt, _ in verifier.calls)
    # Grounding can be reacquired after caption generation for the selected
    # target's evidence pass. Assert the lifecycle ordering that matters:
    # the generator lease is released before the separately selected verifier
    # is first loaded, and no generator reload is needed for verification.
    load_names = [name for kind, name in loads if kind == "load"]
    assert load_names.count("qwen-gen") == 1
    assert load_names.count("other-ver") == 1
    assert backend.peak <= 3.9 + 1e-9
    verifier_load_index = loads.index(("load", "other-ver"))
    generator_unload_index = loads.index(("unload", "qwen-gen"))
    assert generator_unload_index < verifier_load_index
    assert not any(kind == "load" and name == "qwen-gen" for kind, name in loads[verifier_load_index:])
    assert all(target["inspection_operation"]["evidence_view"] == "original"
               for target in result.tavci["targeted_inspections"])
