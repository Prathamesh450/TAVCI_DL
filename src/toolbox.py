"""The set of models/tools available to one analysis run, with budgets and usage accounting.

All model calls made by the pipeline go through :meth:`Toolbox.call`, which enforces the
call/cost budget, records usage, and keeps provenance (``simulated`` / ``remote``) attached.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from PIL import Image

from .gpu_memory import ResidencyManager
from .grounding import Grounder
from .usage import UsageTracker
from .vision_models import VisionLanguageModel, infer_family
from .vision_types import VLMResponse, VLMError, VLMUnavailable


def family_of(model: VisionLanguageModel) -> str:
    return model.family or infer_family(model.model_id, model.provider)


@dataclass
class Toolbox:
    generator: VisionLanguageModel                       # stage 1 (global understanding) and writer
    verifier: Optional[VisionLanguageModel] = None       # independent open-ended probes
    light: Optional[VisionLanguageModel] = None          # optional local lightweight first pass
    grounder: Optional[Grounder] = None
    ocr: Any = None                                      # src.specialists.OCREngine
    clip: Any = None                                     # ImageTextScorer (src.reliability_analyzer.ClipScorer)
    embedder: Any = None                                 # TextEmbedder for caption/answer similarity
    usage: UsageTracker = field(default_factory=UsageTracker)
    notes: List[str] = field(default_factory=list)       # degradations (e.g. "no detector configured")
    residency: Optional[ResidencyManager] = None         # None: models are used as given (hosted / scripted / test setups)
    verification_strategy: Optional[str] = None
    verification_prompt_version: str = ""
    verification_sequential_loading: bool = True
    standard_cpu_mode: bool = False
    standard_cpu_sequential_release: Optional[Callable[["Toolbox"], Dict[str, Any]]] = None
    sequential_verification_events: List[Dict[str, Any]] = field(default_factory=list)

    # -- memory residency ------------------------------------------------------ #
    @staticmethod
    def model_key(model: Any) -> str:
        return f"{getattr(model, 'provider', type(model).__name__)}:{getattr(model, 'model_id', None) or getattr(model, 'name', 'model')}"

    def guard(self, model: Any, fn, name: Optional[str] = None):
        """Run a model call after the applicable local CPU pressure check and residency admission."""
        if self.standard_cpu_mode and model is not None and getattr(model, "local", False):
            from .llama_cpp_backend import local_cpu_resource_snapshot
            from .standard_cpu_policy import evaluate_standard_cpu_resources
            admission = evaluate_standard_cpu_resources(local_cpu_resource_snapshot())
            if not admission.get("ready"):
                raise VLMUnavailable("Standard CPU model call refused by fresh critical OS pressure check: "
                                     + "; ".join(admission.get("blockers", [])))
        try:
            if self.residency is None or model is None or not getattr(model, "local", False):
                return fn()
            return self.residency.run(name or self.model_key(model), model, fn)
        except VLMError:
            raise
        except Exception as exc:
            if self.standard_cpu_mode and model is not None and getattr(model, "local", False):
                raise VLMUnavailable(f"Standard CPU local model execution failed ({type(exc).__name__}): {exc}") from exc
            raise

    def memory_report(self) -> Optional[Dict[str, Any]]:
        return None if self.residency is None else self.residency.report()

    def release_managed_model(self, model: Any, reason: str = "sequential verifier load") -> bool:
        """Release one local model without disturbing other models or remote providers."""
        if model is None or not getattr(model, "local", False):
            return False
        name = self.model_key(model)
        if self.residency is not None and name in self.residency.resident_names():
            return bool(self.residency.release(name, reason))
        unload = getattr(model, "unload", None)
        if callable(unload):
            unload()
            return True
        return False

    def release_generator_for_verifier(self) -> Dict[str, Any]:
        """Release the Standard CPU generator before loading a cross-model verifier."""
        if self.standard_cpu_sequential_release is not None:
            outcome = self.standard_cpu_sequential_release(self)
        else:
            released = self.release_managed_model(self.generator)
            outcome = {"ready": released, "generator_model_id": getattr(self.generator, "model_id", None),
                       "release_method": "model_unload", "released": released}
        if not isinstance(outcome, dict) or outcome.get("ready") is not True:
            raise RuntimeError("Standard CPU sequential release was not confirmed; verifier loading is refused")
        self.sequential_verification_events.append(dict(outcome))
        return dict(outcome)

    def release_all(self, reason: str = "run finished") -> None:
        if self.residency is not None:
            self.residency.release_all(reason)

    # -- verification level ---------------------------------------------------- #
    def verification_level(self, claims_verified: bool = True) -> Dict[str, Any]:
        """What kind of checking the claims can receive in this configuration. Never claims more than was configured."""
        gen = self.generator_family
        iv = self.independent_verifier()
        if not claims_verified:
            return {"level": "none", "independent_verifier": None, "generator_family": gen,
                    "statement": "Claims were NOT verified (verification is switched off in this mode)."}
        if self.verification_strategy == "self":
            return {"level": "self_model", "strategy": "self", "independent_verifier": None,
                    "generator_family": gen,
                    "statement": "The caption-generation model also assessed selected claims against the original image. This is self-verification, not independent verification or human ground truth."}
        if self.verification_strategy == "cross_model" and self.verifier is not None:
            fam = family_of(self.verifier)
            return {"level": "cross_model", "strategy": "cross_model", "verifier_model_id": self.verifier.model_id,
                    "verifier_family": fam, "generator_family": gen,
                    "independent": fam != gen,
                    "statement": ("A separately selected model assessed selected claims against the original image. "
                                  + ("It belongs to a different family; its prediction is still not human ground truth." if fam != gen
                                     else "It is a distinct checkpoint in the same family, so family-level independence is not claimed."))}
        if iv is not None and "vqa" in iv.capabilities:
            fam = family_of(iv)
            return {"level": "independent_vlm", "independent_verifier": iv.model_id, "verifier_family": fam, "generator_family": gen,
                    "statement": (f"Claims were checked with a second model from a different family ({fam} vs {gen}) plus model-free evidence. "
                                  "This lowers but does not remove hallucination risk; claims without supporting evidence are marked unverified.")}
        if self.verifier is not None:
            return {"level": "model_free_only", "independent_verifier": None, "generator_family": gen,
                    "statement": ("The configured verifier is from the SAME family as the generator, so it is not counted as independent. "
                                  "Only model-free evidence (detector, CLIP, OCR, pixel statistics) was used; most claims remain unverified.")}
        return {"level": "model_free_only", "independent_verifier": None, "generator_family": gen,
                "statement": ("No independent verifier model is configured. Only model-free evidence (detector, CLIP, OCR, pixel statistics) "
                              "was used. Claims the generator made that this evidence could not confirm are marked unverified; "
                              "the output must not be read as a verified description.")}

    # -- calls ---------------------------------------------------------------- #
    def call(self, model: VisionLanguageModel, images: Sequence[Image.Image], prompt: str, *,
             stage: str, system: Optional[str] = None, json_mode: bool = False, max_tokens: int = 1024,
             temperature: Optional[float] = None, purpose: str = "") -> VLMResponse:
        self.usage.check()
        resp = self.guard(model, lambda: model.generate(images, prompt, system=system, json_mode=json_mode, max_tokens=max_tokens,
                                                        temperature=temperature, purpose=purpose or stage))
        self.usage.record(resp, stage, purpose)
        return resp

    def make_call(self, stage: str):
        """Return a ``(model, images, prompt, **kw) -> VLMResponse`` callable bound to a stage name."""
        def _c(model, images, prompt, **kw):
            kw.pop("stage", None)
            return self.call(model, images, prompt, stage=stage, **kw)
        return _c

    # -- independence ----------------------------------------------------------- #
    @property
    def generator_family(self) -> str:
        return family_of(self.generator)

    def independent_verifier(self) -> Optional[VisionLanguageModel]:
        """A verifier is *independent* only if it comes from a different model family than the generator."""
        v = self.verifier
        if v is not None and family_of(v) != self.generator_family:
            return v
        return None

    def active_models(self) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for role, m in (("generator", self.generator), ("verifier", self.verifier), ("light", self.light)):
            if m is not None:
                out[role] = m.describe()
        if self.grounder is not None:
            out["grounder"] = {"name": self.grounder.name, "simulated": self.grounder.simulated}
        if self.ocr is not None:
            out["ocr"] = {"name": getattr(self.ocr, "name", "ocr"), "simulated": getattr(self.ocr, "simulated", False)}
        if self.clip is not None:
            out["clip"] = {"name": getattr(self.clip, "name", "clip")}
        return out
