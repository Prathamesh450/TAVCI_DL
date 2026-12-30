"""Multi-stage visual understanding: global -> multi-scale -> grounding -> specialists -> claim verification.

``UnderstandingPipeline.run(image)`` returns an :class:`UnderstandingResult` that preserves the selected model-generated
caption as an explicitly unverified draft and renders its claim-level evidence assessment separately. Evidence-grounded
facts are stated only when supported by evidence from the ORIGINAL image.

Enhancement awareness
---------------------
Enhanced variants (denoised / sharpened / ...) are optional *candidates*. Each candidate's caption is split into
claims and every claim is verified against the original image (the same evidence cache is shared). A candidate
wins over the original only if its verified-supported score beats the original's by a margin; ties go to the
original. Claims that appear only in an enhanced candidate and are not supported by the original are reported as
``enhancement_dependent`` and never promoted.

Everything is budgeted (``ModeBudget``), lazily loaded, and degrades gracefully: a missing grounder, OCR engine or
verifier is reported in ``result.notes`` and lowers what can be *verified*, never what is *claimed*.
"""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from config import EnhancementParams
from .claim_verifier import (CLAIM_PARSER_VERSION, TARGET_INSPECTION_POLICY_VERSION, ClaimExtractor,
                             ClaimVerifier, InspectionContext, VerifierConfig, build_ledger, importance_rank)
from .development_caption import (DEVELOPMENT_EXTRACTION_POLICY, RECONSTRUCTION_POLICY,
                                  DevelopmentClaimExtractor, development_source_fingerprint,
                                  load_development_caption_policy, reconstruct_caption)
from .observation_first import OBSERVATION_FIRST_POLICY_ID
from .caption_quality import (assess_caption_quality, build_selection_axes,
                              compare_caption_quality, factual_reliability_summary,
                              resolve_final_selection)
from .grounding import GENERIC_VOCAB
from .open_world import describe_regions, mark_prompted, novel_terms, propose_regions, unexplained
from .image_enhancement import apply_enhancements, array_to_pil, pil_to_rgb_array
from .image_quality import compute_quality
from .model_router import (MODES, AnalysisSignals, ModeBudget, RouteDecision, TaskRoute, decide_next, get_mode, route_task)
from .multiscale import View, plan_views, resized, visual_complexity
from .output_formats import FORMATS, RenderInput, render, render_with_writer
from .specialists import OCRResult, SpecialistResult, VLMOCREngine, run_extractor
from .text_matching import TextMatcher
from .tavci import (DEFAULT_SELECTOR_WEIGHTS, DEFAULT_TRANSFORMATIONS, DEFAULT_UNCERTAINTY_WEIGHTS,
                    SELECTOR_ALGORITHM_ID, SELECTOR_ALGORITHM_VERSION, align_claims,
                    build_tavci_report, experiment_configuration, prioritize_targeted_claims,
                    rank_targeted_claims, transformation_provenance)
from .toolbox import Toolbox, family_of
from .vision_types import (BudgetExceeded, Claim, ClaimVerdict, Detection, K_OBJECT, PARTIAL, SUPPORTED, UNCERTAIN, UNSUPPORTED, VLMError, VLMUnavailable,
                           OriginalImageEvidenceContext, detection_geometry_error, short)

GLOBAL_PROMPT = ("Describe this image accurately in two to four sentences. Mention only what is clearly visible. If something "
                 "is unclear, say that it is unclear instead of guessing. Do not guess names, brands, or text you cannot read.")
DETAIL_PROMPT = "Describe, in one or two sentences, only what is clearly visible in this image crop. If something is unclear, say so."
@dataclass
class UnderstandingConfig:
    mode: str = "balanced"
    caption_prompt: Optional[str] = None
    base_call_budget: Optional[int] = None   # explicit per-image cap for controlled paired ablations
    enhancement_extra_call_budget: int = 0   # additional candidate/evidence calls for legacy enhancement processing
    verify_claims: Optional[bool] = None     # override the mode default for research ablations
    enhancement_candidate_policy: Optional[str] = None  # never | when_degraded | always
    category_hint: Optional[str] = None
    formats: Sequence[str] = ("short", "detailed", "comprehensive", "technical", "accessibility")
    use_writer: bool = False
    enable_enhancement: bool = True            # False: never create enhancement candidates (ablation: system D)
    auto_escalate: bool = False
    enhancement_params: Optional[EnhancementParams] = None
    unsupported_penalty: float = 1.0           # normalized evidence-balance penalty (display only)
    switch_margin: float = 1.0                 # minimum net semantic evidence advantage for a candidate selection
    verifier: VerifierConfig = field(default_factory=VerifierConfig)
    extra_candidates: Dict[str, Image.Image] = field(default_factory=dict)   # e.g. externally degraded/enhanced images
    enable_tavci: bool = False
    tavci_transformations: Sequence[str] = DEFAULT_TRANSFORMATIONS
    tavci_targeted_claim_limit: int = 4
    tavci_extra_call_budget: int = 6
    targeted_inspection_call_budget: Optional[int] = None
    tavci_candidate_extra_call_budget: int = 0
    tavci_use_grounder: bool = True
    tavci_grounder_query_limit: int = 20
    tavci_grounder_max_detections: int = 20
    tavci_use_ocr: bool = False
    tavci_selector_strategy: str = "tavci"
    tavci_selector_weights: Dict[str, float] = field(default_factory=dict)
    tavci_random_seed: Optional[int] = None
    tavci_condition_id: str = ""
    tavci_run_uuid: str = ""
    human_caption_quality_preference: Optional[str] = None  # supply only after real blinded annotation
    provisional_caption_quality_preference: Optional[str] = None  # caller-supplied diagnostic, never a final-selection override
    human_caption_quality_preference_provenance: Optional[Dict[str, Any]] = None  # retained as unverified metadata
    verification_strategy: Optional[str] = None  # self | cross_model | disabled; never enters selection
    verification_model_id: Optional[str] = None
    verification_prompt_version: str = ""
    verification_sequential_model_loading: bool = True
    development_caption_reconstruction: bool = False
    development_execution_profile: str = "full_evidence_enabled"  # qwen_only_lightweight | full_evidence_enabled
    analysis_input_signature: str = ""  # UI-only opaque settings/image key; never an image path
    # Optional prospective Phase 27 ranker. None preserves every existing mode,
    # including frozen Official Research E/F/G behavior.
    deep_learning_ranker: Any = None
    # Checkpoint-independent Phase 28 collection of CRN pre-inspection features.
    collect_crn_features: bool = False
    crn_degradation_context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateOutcome:
    key: str
    caption: str
    claims: List[Claim]
    verdicts: List[ClaimVerdict]
    score: float
    n_supported: int
    n_unsupported: int
    enhancement_dependent: List[str] = field(default_factory=list)
    error: str = ""
    score_components: Dict[str, Any] = field(default_factory=dict)
    factual_reliability: Dict[str, Any] = field(default_factory=dict)
    caption_quality: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"key": self.key, "caption": self.caption, "score": round(self.score, 3), "n_claims": len(self.claims),
                "n_supported": self.n_supported, "n_unsupported": self.n_unsupported,
                "enhancement_dependent": self.enhancement_dependent, "error": self.error,
                "score_components": self.score_components,
                "factual_reliability": self.factual_reliability,
                "caption_quality": self.caption_quality,
                "claims": [claim.to_dict() for claim in self.claims],
                "verdicts": [verdict.to_dict() for verdict in self.verdicts]}


@dataclass
class UnderstandingResult:
    mode: str
    route: TaskRoute
    selected: str
    selection_reason: str
    candidates: Dict[str, CandidateOutcome]
    detections: List[Detection]
    views: List[Dict[str, Any]]
    ocr: Optional[OCRResult]
    specialist: Optional[SpecialistResult]
    ledger: Dict[str, Any]
    outputs: Dict[str, str]
    writer_audit: Dict[str, Any]
    decision: RouteDecision
    abstained: bool
    usage: Dict[str, Any]
    models: Dict[str, Any]
    notes: List[str]
    simulated: bool
    timings_ms: Dict[str, float]
    escalated_from: Optional[str] = None
    verification: Dict[str, Any] = field(default_factory=dict)     # level: none | model_free_only | independent_vlm (+ statement)
    open_world: Dict[str, Any] = field(default_factory=dict)             # novel terms, class-agnostic unexplained regions
    memory: Optional[Dict[str, Any]] = None                        # residency events / peaks when a ResidencyManager is active
    tavci: Dict[str, Any] = field(default_factory=dict)
    model_assisted_expanded_output: Dict[str, Any] = field(default_factory=dict)
    caption_reconstruction: Optional[Dict[str, Any]] = None
    experiment_config: Dict[str, Any] = field(default_factory=dict)
    supplemental_region_observations: List[Dict[str, Any]] = field(default_factory=list)
    view_images: Dict[str, Image.Image] = field(default_factory=dict, repr=False)
    selection_axes: Dict[str, Any] = field(default_factory=dict)
    execution_provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"mode": self.mode, "route": self.route.to_dict(), "selected": self.selected, "selection_reason": self.selection_reason,
                "candidates": {k: v.to_dict() for k, v in self.candidates.items()},
                "detections": [d.to_dict() for d in self.detections], "views": self.views,
                "ocr": self.ocr.to_dict() if self.ocr else None, "specialist": self.specialist.to_dict() if self.specialist else None,
                "ledger": self.ledger, "outputs": self.outputs, "writer_audit": self.writer_audit, "decision": self.decision.to_dict(),
                "abstained": self.abstained, "usage": self.usage, "models": self.models, "notes": self.notes,
                "simulated": self.simulated, "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
                "escalated_from": self.escalated_from, "verification": self.verification, "memory": self.memory,
                "open_world": self.open_world, "tavci": self.tavci,
                "model_assisted_expanded_output": self.model_assisted_expanded_output,
                **({"caption_reconstruction": self.caption_reconstruction}
                   if self.caption_reconstruction is not None else {}),
                "selection_axes": self.selection_axes,
                "supplemental_region_observations": self.supplemental_region_observations,
                "experiment_config": self.experiment_config,
                "execution_provenance": self.execution_provenance}


def candidate_score(verdicts: Sequence[ClaimVerdict], lam: float = 1.0) -> float:
    """Normalized evidence balance; uncertain details are neutral, not negative or positive."""
    by_slot: Dict[Tuple[str, str, str, str], ClaimVerdict] = {}
    for v in verdicts:
        c = v.claim
        slot = (c.kind, c.subject.casefold(), c.property_name.casefold(), c.value.casefold(), c.object.casefold())
        prior = by_slot.get(slot)
        rank = lambda row: (3 if row.verified and row.status == UNSUPPORTED and row.contradiction >= 0.30 else
                            2 if row.verified and row.status == SUPPORTED else
                            1 if row.verified and row.status == PARTIAL else 0)
        if prior is None or rank(v) > rank(prior):
            by_slot[slot] = v
    if not by_slot:
        return 0.0
    balance = 0.0
    for v in by_slot.values():
        if not v.verified:
            continue
        if v.status == SUPPORTED:
            balance += 1.0
        elif v.status == PARTIAL:
            balance += 0.5
        elif v.status == UNSUPPORTED and v.contradiction >= 0.30:
            balance -= max(0.0, float(lam))
    return balance / len(by_slot)


def degradation_hints(rgb: np.ndarray) -> List[str]:
    """Which enhancement candidates are *plausibly* useful, from simple quality indicators (not a verdict)."""
    q = compute_quality(rgb)
    hints = []
    if q.noise_sigma > 6.0:
        hints.append("denoised")
    if q.sharpness < 60.0:
        hints.append("sharpened")
    if q.mean_brightness < 70 or q.mean_brightness > 195 or q.contrast < 35:
        hints += ["brightness_contrast", "gamma"]
    return hints


class UnderstandingPipeline:
    def __init__(self, toolbox: Toolbox, config: Optional[UnderstandingConfig] = None) -> None:
        self.tb = toolbox
        self.cfg = config or UnderstandingConfig()
        self.extractor = (DevelopmentClaimExtractor() if self.cfg.development_caption_reconstruction
                          and self.cfg.verification_strategy == "self" else ClaimExtractor())
        self.matcher = TextMatcher()

    # ------------------------------------------------------------------ #
    def _caption(self, image: Image.Image, prompt: str, stage: str) -> str:
        try:
            return self.tb.call(self.tb.generator, [image], prompt, stage=stage, max_tokens=300, temperature=0.0).text.strip()
        except (VLMError, BudgetExceeded) as e:
            if stage == "global_understanding":
                raise
            self.tb.notes.append(f"{stage} failed: {short(str(e), 140)}")
            return ""

    def _ocr(self, img: Image.Image, mode: ModeBudget, route: TaskRoute) -> Tuple[Optional[OCRResult], Optional[str]]:
        eng = self.tb.ocr
        target_only = self.cfg.verification_strategy in {"self", "cross_model"}
        if eng is None and not target_only and self.tb.independent_verifier() is not None and route.specialist is not None:
            eng = VLMOCREngine(self.tb.independent_verifier(), self.tb.generator_family, self.tb.make_call("ocr"))
        if eng is None:
            return None, None
        ok, why = eng.available()
        if not ok:
            self.tb.notes.append(f"OCR unavailable: {short(why, 120)}")
            return None, None
        try:
            res = eng.read(img)
        except (VLMError, BudgetExceeded) as e:
            self.tb.notes.append(f"OCR failed: {short(str(e), 120)}")
            return None, None
        return res, res.text

    def _ground(self, img: Image.Image) -> Tuple[List[Detection], bool]:
        g = self.tb.grounder
        if g is None:
            return [], False
        ok, why = g.available()
        if not ok:
            self.tb.notes.append(f"grounder unavailable: {short(why, 120)}")
            return [], False
        try:
            return self.tb.guard(g, lambda: g.detect(img, GENERIC_VOCAB, 40)), True
        except (VLMError, BudgetExceeded) as e:
            self.tb.notes.append(f"grounding failed: {short(str(e), 120)}")
            return [], False

    # ------------------------------------------------------------------ #
    def run(self, image: Image.Image) -> UnderstandingResult:
        # Keep raw caption/parser traces scoped to one image run and include them
        # in the audit JSON instead of leaving only the last candidate in memory.
        self.extractor.debug_records = []
        if self.tb.residency is not None:
            # Report memory extrema for this image operation across sequential
            # generator/verifier calls, rather than only the final model call.
            self.tb.residency.monitor.reset_operation()
        mode = get_mode(self.cfg.mode)
        usage = self.tb.usage
        saved_max = usage.max_calls
        start_calls = usage.n_calls
        explicit_target_budget = self.cfg.targeted_inspection_call_budget is not None
        targeted_allowance = (max(0, int(self.cfg.targeted_inspection_call_budget))
                              if explicit_target_budget else max(0, int(self.cfg.tavci_extra_call_budget)))
        # Preserve the old single allowance for direct API callers, while the
        # experiment runner supplies both independent budgets explicitly.
        tavci_candidate_allowance = (max(0, int(self.cfg.tavci_candidate_extra_call_budget))
                                     if explicit_target_budget else max(0, int(self.cfg.tavci_extra_call_budget)))
        if not self.cfg.enable_tavci:
            targeted_allowance = tavci_candidate_allowance = 0
        enhancement_policy = self.cfg.enhancement_candidate_policy or mode.enhancement_candidates
        enhancement_allowance = (max(0, int(self.cfg.enhancement_extra_call_budget))
                                 if self.cfg.enable_enhancement and enhancement_policy != "never" else 0)
        base_budget = int(self.cfg.base_call_budget) if self.cfg.base_call_budget is not None else mode.max_calls
        if base_budget < 1:
            raise ValueError("base_call_budget must be at least one")
        base_limit = start_calls + base_budget if saved_max is None else min(saved_max, start_calls + base_budget)
        overall_limit = (start_calls + base_budget + enhancement_allowance + tavci_candidate_allowance + targeted_allowance
                         if saved_max is None else min(saved_max, start_calls + base_budget + enhancement_allowance +
                                                       tavci_candidate_allowance + targeted_allowance))
        candidate_limit = min(overall_limit, base_limit + enhancement_allowance + tavci_candidate_allowance)
        usage.max_calls = candidate_limit
        try:
            res = self._run(image, mode, candidate_call_limit=candidate_limit,
                            overall_safety_limit=overall_limit, targeted_call_budget=targeted_allowance)
        finally:
            usage.max_calls = saved_max
        if res.decision.action == "escalate" and self.cfg.auto_escalate and mode.name != "deep":
            nxt = "deep" if mode.name == "balanced" else "balanced"
            cfg2 = UnderstandingConfig(**{**self.cfg.__dict__, "mode": nxt, "auto_escalate": False})
            res2 = UnderstandingPipeline(self.tb, cfg2).run(image)
            res2.escalated_from = mode.name
            res2.notes.insert(0, f"escalated from '{mode.name}' to '{nxt}': " + "; ".join(res.decision.reasons))
            return res2
        return res

    def _run(self, image: Image.Image, mode: ModeBudget, candidate_call_limit: Optional[int] = None,
             overall_safety_limit: Optional[int] = None, targeted_call_budget: Optional[int] = None) -> UnderstandingResult:
        t = {}
        t0 = time.perf_counter()
        run_uuid = str(uuid.UUID(self.cfg.tavci_run_uuid)) if self.cfg.tavci_run_uuid else str(uuid.uuid4())
        development_active = bool(self.cfg.development_caption_reconstruction
                                  and self.cfg.verification_strategy == "self")
        development_policy = load_development_caption_policy() if development_active else None
        development_profile = (self.cfg.development_execution_profile if development_active
                               else "not_applicable")
        if development_active and development_profile not in {"qwen_only_lightweight", "full_evidence_enabled"}:
            raise ValueError("development_execution_profile must be qwen_only_lightweight or full_evidence_enabled")
        lightweight_development = development_active and development_profile == "qwen_only_lightweight"
        if lightweight_development:
            # Keep generation/candidate/claim stages intact while avoiding optional auxiliary
            # detector, crop/tile, specialist, second-opinion and model-routing work.
            mode = replace(mode, ground=False, max_regions=0, max_tiles=0,
                           specialists=False, second_opinion=False)
        source_fingerprint = development_source_fingerprint() if development_active else None
        generator_identity = {
            "model_id": getattr(self.tb.generator, "model_id", ""),
            "revision": getattr(self.tb.generator, "revision", None),
            "checkpoint_identity": dict(getattr(self.tb.generator, "checkpoint_identity", {}) or {}),
            "provider": getattr(self.tb.generator, "provider", ""),
        }
        execution_provenance = {
            "analysis_run_id": run_uuid,
            "analysis_input_signature": self.cfg.analysis_input_signature or None,
            "development_policy_id": RECONSTRUCTION_POLICY if development_active else None,
            "development_policy_version": development_policy.get("schema") if development_policy else None,
            "development_execution_profile": development_profile,
            "extractor_id": DEVELOPMENT_EXTRACTION_POLICY if development_active else CLAIM_PARSER_VERSION,
            "reconstruction_enabled": development_active,
            "reconstruction_execution_status": "pending" if development_active else "not_selected",
            "verification_strategy": self.cfg.verification_strategy or "mode_default",
            "generator_identity": generator_identity,
            "verifier_identity": ({**generator_identity, "strategy": "self"}
                                  if development_active else {
                                      "model_id": getattr(self.tb.verifier, "model_id", None),
                                      "revision": getattr(self.tb.verifier, "revision", None),
                                      "provider": getattr(self.tb.verifier, "provider", None)}),
            "source_fingerprint": source_fingerprint,
        }
        original = image.convert("RGB")
        n_notes0 = len(self.tb.notes)
        verify_claims = mode.verify_claims if self.cfg.verify_claims is None else bool(self.cfg.verify_claims)
        if self.cfg.verification_strategy in {"self", "cross_model"}:
            if self.cfg.verification_strategy == "self" and self.tb.verifier is not self.tb.generator:
                raise ValueError("self verification requires the configured generation model instance as verifier")
            if self.cfg.verification_strategy == "cross_model" and (
                    self.tb.verifier is None or self.tb.verifier is self.tb.generator):
                raise ValueError("cross_model verification requires a separately configured verifier instance")
            if self.cfg.verification_model_id and self.tb.verifier is not None:
                actual_id = getattr(self.tb.verifier, "registry_key", self.tb.verifier.model_id)
                if str(actual_id) != str(self.cfg.verification_model_id):
                    raise ValueError("configured verifier model identity differs from verification_model_id")
        enhancement_policy = self.cfg.enhancement_candidate_policy or mode.enhancement_candidates
        caption_prompt = self.cfg.caption_prompt or GLOBAL_PROMPT
        if enhancement_policy not in {"never", "when_degraded", "always"}:
            raise ValueError("enhancement_candidate_policy must be never, when_degraded, or always")
        rgb = pil_to_rgb_array(original)

        # Phase order (matters when models must be resident one at a time):
        #   0 grounder -> 1 generator (route, captions, crops, specialist) -> 2 verifier (probes, deferred VLM-OCR) -> 3 writer
        # -- stage 2a: grounding (before the generator so a large detector can be evicted afterwards) -----
        t1 = time.perf_counter()
        dets, grounded = self._ground(original) if mode.ground else ([], False)
        generic_grounder_ran = bool(grounded)

        # -- route -----------------------------------------------------------
        route = route_task(original, (None if lightweight_development else
                                      self.tb if mode.name != "fast" else None), self.cfg.category_hint)

        # -- stage 2b: OCR, views ------------------------------------------------
        defer_ocr = self._defer_vlm_ocr(route, mode)
        ocr, ocr_text = ((None, None) if defer_ocr else
                         (self._ocr(original, mode, route) if (mode.specialists and route.specialist) else (None, None)))
        if defer_ocr:
            self.tb.notes.append("OCR by the verifier model is deferred until the generator has been unloaded (sequential residency); "
                                 "the specialist extractor therefore ran without OCR text")
        views = plan_views(original, detections=dets, max_regions=mode.max_regions, max_tiles=mode.max_tiles,
                           use_tiles=mode.max_tiles > 0) if mode.max_regions or mode.max_tiles else \
            plan_views(original, use_tiles=False, max_regions=0)
        t["grounding_ocr_views"] = (time.perf_counter() - t1) * 1000

        # -- stage 1: global understanding of the original ---------------------
        t1 = time.perf_counter()
        orig_caption = self._caption(views[0].image, caption_prompt, "global_understanding")
        if not orig_caption:
            detail = self.tb.notes[-1] if self.tb.notes else "no caption text was returned"
            raise VLMUnavailable("Original-image global understanding failed; analysis stopped instead of returning a heuristic-only result. "
                                 + short(detail, 240))
        t["global"] = (time.perf_counter() - t1) * 1000

        # -- stage 3: specialist --------------------------------------------------
        specialist = None
        if mode.specialists and route.specialist in ("chart", "diagram", "table") and "json" in self.tb.generator.capabilities:
            try:
                specialist = run_extractor(route.specialist, original, self.tb.generator, ocr_text, self.tb.make_call("specialist"))
            except BudgetExceeded:
                self.tb.notes.append("budget reached before the specialist extractor ran")

        # -- candidates ------------------------------------------------------------
        t1 = time.perf_counter()
        images: Dict[str, Image.Image] = {"original": original}
        captions: Dict[str, str] = {"original": orig_caption}
        transformation_records: Dict[str, Dict[str, Any]] = {}
        valid_transforms = set(DEFAULT_TRANSFORMATIONS)
        requested_tavci = tuple(dict.fromkeys(self.cfg.tavci_transformations)) if self.cfg.enable_tavci else ()
        invalid = sorted(set(requested_tavci) - valid_transforms)
        if invalid:
            raise ValueError(f"unknown TAVCI transformation(s): {invalid}; choose from {sorted(valid_transforms)}")
        source_image_hash = hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
        use_legacy_enhancement = enhancement_policy != "never" and self.cfg.enable_enhancement
        enh = apply_enhancements(rgb, self.cfg.enhancement_params) if (use_legacy_enhancement or requested_tavci) else {}
        legacy_keys = (list(enh) if enhancement_policy == "always" else
                       [k for k in degradation_hints(rgb) if k in enh]) if use_legacy_enhancement else []
        for k in legacy_keys:
            images[k] = enh[k].pil
            transformation_records[k] = transformation_provenance(k, enh[k], original.size, source_image_hash)
        for k in requested_tavci:
            images[k] = enh[k].pil
            transformation_records[k] = transformation_provenance(k, enh[k], original.size, source_image_hash)
        enhancement_candidate_keys = set(legacy_keys) | set(self.cfg.extra_candidates)
        images.update(self.cfg.extra_candidates)
        for key, candidate_image in self.cfg.extra_candidates.items():
            transformation_records[key] = {
                "id": key, "type": "external candidate", "parameters": {},
                "dimensions": {"width": candidate_image.width, "height": candidate_image.height},
                "original_dimensions": {"width": original.width, "height": original.height},
                "coordinate_mapping": "unknown; external candidate provenance was not supplied",
                "information_loss_risk": "unknown", "sequence": [], "processing_ms": None,
                "method": "external; provenance unavailable",
                "source_image_sha256": source_image_hash,
            }
        for k, im in images.items():
            if k == "original":
                continue
            base_limit = self.tb.usage.max_calls
            if (self.cfg.enable_tavci and k in requested_tavci) or (use_legacy_enhancement and k in legacy_keys):
                self.tb.usage.max_calls = candidate_call_limit
            try:
                captions[k] = self._caption(resized(im, 1024), caption_prompt, f"candidate_caption:{k}")
            finally:
                self.tb.usage.max_calls = base_limit
        supplemental_observations: List[Dict[str, Any]] = []
        claims_by_candidate: Dict[str, List[Claim]] = {}
        parser_debug_by_candidate: Dict[str, Dict[str, Any]] = {}
        development_extracted: Dict[str, List[Claim]] = {}
        development_extraction_debug: Dict[str, Any] = {}
        if development_active:
            development_extracted = self.extractor.extract_captions_with_model(
                captions, self.tb,
                max_claims_per_caption=int(development_policy["claim_extraction"]["max_claims_per_caption"]))
            development_extraction_debug = dict(self.extractor.last_debug)
            if development_extraction_debug.get("execution_status") != "completed":
                self.tb.notes.append("Structured development claim extraction did not complete: "
                                     + str(development_extraction_debug.get("reason") or
                                           development_extraction_debug.get("execution_status")))
        for key, cap in captions.items():
            claims = ((development_extracted.get(key, []) if development_active else
                       self.extractor.extract(cap, key)) if cap else [])
            if development_active:
                parser_debug_by_candidate[key] = {
                    "parser": DEVELOPMENT_EXTRACTION_POLICY,
                    "extractor_id": DEVELOPMENT_EXTRACTION_POLICY,
                    "execution_status": development_extraction_debug.get("execution_status", "not_attempted"),
                    "accepted_claims": development_extraction_debug.get("accepted_claims", {}).get(key, []),
                    "rejected_fragments": development_extraction_debug.get("rejected_candidates", {}).get(key, []),
                    "source_trace": development_extraction_debug.get("source_trace", {}).get(key, []),
                }
            else:
                parser_debug_by_candidate[key] = dict(self.extractor.last_debug) if cap else {}
            source_image = images[key]
            source_hash = self._pixel_sha256(source_image)
            for claim in claims:
                claim.candidate = key
                claim.transformation_id = key if key in transformation_records else ""
                claim.transformation_provenance = transformation_records.get(key, {})
                claim.view_id = f"{key}:global"
                claim.source_type = "global_candidate_caption"
                claim.source_image_hash = source_hash
                claim.source_model = self.tb.generator.model_id
                claim.crop_coordinates = None
            claims_by_candidate[key] = claims
        if mode.max_regions and captions.get("original"):
            supplemental_observations = self._detail_observations(views, source_image_hash)
        first_claims = claims_by_candidate.get("original", [])
        tavci_view_keys = ["original", *requested_tavci]
        tavci_claims_by_view = {key: claims_by_candidate.get(key, []) for key in tavci_view_keys
                                if key in claims_by_candidate and captions.get(key)}
        tavci_trajectories, _ = align_claims(tavci_claims_by_view, self.matcher) if self.cfg.enable_tavci else ([], [])
        # open-world: words the fixed detector vocabulary cannot cover become *prompted* detector queries; salient regions that no
        # detection explains are collected (class-agnostic, unlabelled)
        novel: List[str] = []
        proposals: List[Detection] = []
        novel_grounder_ran = False
        if mode.ground and orig_caption:
            novel = novel_terms([c.value or c.subject for c in first_claims if c.kind == K_OBJECT], GENERIC_VOCAB)
            g = self.tb.grounder
            if novel and g is not None and grounded:
                try:
                    dets = list(dets) + mark_prompted(self.tb.guard(g, lambda: g.detect(original, novel, 20)))
                    novel_grounder_ran = True
                except (VLMError, BudgetExceeded) as e:
                    self.tb.notes.append(f"open-vocabulary query failed: {short(str(e), 100)}")
            try:
                proposals = propose_regions(original)
            except Exception as e:  # noqa: BLE001 - classical proposals must never break a run
                self.tb.notes.append(f"region proposals failed: {short(str(e), 100)}")
        # Acquire one selector-independent detector context from all configured
        # transformed global-caption claims before E/F/G ranking is performed.
        tavci_detector_query_candidates: List[str] = []
        if self.cfg.enable_tavci and self.cfg.tavci_use_grounder:
            for view_key in requested_tavci:
                for claim in claims_by_candidate.get(view_key, []):
                    term = (claim.value or claim.subject) if claim.kind == K_OBJECT else claim.subject
                    term = " ".join(str(term or "").casefold().strip(" .,:;!?\\t\\r\\n").split())
                    if term and term not in tavci_detector_query_candidates:
                        tavci_detector_query_candidates.append(term)
        query_limit = max(0, int(self.cfg.tavci_grounder_query_limit))
        tavci_detector_queries = tavci_detector_query_candidates[:query_limit]
        detector_query_limit_reached = len(tavci_detector_query_candidates) > query_limit
        common_grounder_ran = False
        if tavci_detector_queries:
            g = self.tb.grounder
            if g is None:
                self.tb.notes.append("TAVCI common original-image localization unavailable: no grounder is configured")
            else:
                ok, why = g.available()
                if not ok:
                    self.tb.notes.append(f"TAVCI common original-image localization unavailable: {short(why, 120)}")
                else:
                    try:
                        prompted = mark_prompted(self.tb.guard(g, lambda: g.detect(
                            original, tavci_detector_queries, max(0, int(self.cfg.tavci_grounder_max_detections)))))
                        dets = list(dets) + prompted
                        grounded = True
                        common_grounder_ran = True
                    except (VLMError, BudgetExceeded) as e:
                        self.tb.notes.append(f"TAVCI common original-image localization failed: {short(str(e), 120)}")
        if self.cfg.enable_tavci and self.cfg.tavci_use_ocr and ocr is None and any(
                c.kind == "text" for c in (c for cs in tavci_claims_by_view.values() for c in cs)):
            ocr, ocr_text = self._ocr(original, mode, route)
            if ocr is None:
                self.tb.notes.append("TAVCI text-claim inspection requested, but no OCR specialist returned evidence")
        t["candidates"] = (time.perf_counter() - t1) * 1000

        # -- stage 4: verification against the ORIGINAL (verifier phase) --------------------
        t1 = time.perf_counter()
        if defer_ocr:
            ocr, ocr_text = self._ocr(original, mode, route)
        invalid_detection_count = sum(
            1 for detection in dets
            if detection_geometry_error(detection.box, original.width, original.height))
        if invalid_detection_count:
            self.tb.notes.append(
                f"Excluded {invalid_detection_count} original-image detector record(s) with invalid geometry")
            dets = [detection for detection in dets
                    if not detection_geometry_error(detection.box, original.width, original.height)]
        # This immutable object is created from the actual decoded original image
        # and pipeline-owned original detector outputs, separately from serialized
        # target rows. The admission builder receives it as an independent argument.
        trusted_original_image_context = OriginalImageEvidenceContext.from_image(original, dets)
        if trusted_original_image_context.image_rgb_sha256 != source_image_hash:
            raise RuntimeError("original-image context hash differs from pipeline source-image hash")
        ctx = InspectionContext(original, dets, grounded,
                                (set(GENERIC_VOCAB) | set(novel) | set(tavci_detector_queries)) if grounded else set(),
                                ocr, ocr is not None,
                                original_image_evidence_context=trusted_original_image_context)
        grounder = self.tb.grounder
        evidence_context = {
            "schema": "tavci-original-evidence-context-v3",
            "trusted_detection_context_schema_version": 2,
            "source_image_sha256": source_image_hash,
            "image_width": original.width, "image_height": original.height,
            "original_image_identity_schema": trusted_original_image_context.original_image_identity_schema,
            "original_image_identity_sha256": trusted_original_image_context.original_image_identity_sha256,
            "image_color_representation": trusted_original_image_context.image_color_representation,
            "trusted_detection_context_id": trusted_original_image_context.context_id,
            "detector": {
                "provider": getattr(grounder, "name", type(grounder).__name__ if grounder else None),
                "model_id": getattr(grounder, "model_id", None),
                "family": getattr(grounder, "family", None),
                "generic_stage_completed": generic_grounder_ran,
                "generic_query_set": list(GENERIC_VOCAB) if mode.ground else [],
                "original_caption_novel_queries": list(novel),
                "common_transformed_global_claim_query_set": list(tavci_detector_queries),
                "transformed_query_candidates_truncated": bool(detector_query_limit_reached),
                "query_limit": query_limit,
                "max_detections_per_common_batch": max(0, int(self.cfg.tavci_grounder_max_detections)),
                "original_novel_query_batch_completed": novel_grounder_ran,
                "common_transformed_claim_query_batch_completed": common_grounder_ran,
                "batch_count": int(generic_grounder_ran) + int(novel_grounder_ran) + int(common_grounder_ran),
                "detections": [{**d.to_dict(), "family": d.family} for d in dets],
            },
            "ocr": {"ran": bool(ocr is not None), "engine": getattr(ocr, "engine", None),
                    "family": getattr(ocr, "family", None), "result": ocr.to_dict() if ocr is not None else None},
        }
        evidence_context_sha256 = hashlib.sha256(json.dumps(
            evidence_context, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        verifier = ClaimVerifier(self.tb, self.cfg.verifier, self.matcher)
        verifier._targeted_only = self.cfg.verification_strategy in {"self", "cross_model"}
        outcomes: Dict[str, CandidateOutcome] = {}
        orig_claims = claims_by_candidate.get("original", [])
        # Establish the original-image baseline before deciding what transformation
        # disagreements are worth inspecting. This does not change the selected mode.
        orig_verdicts = verifier.verify(orig_claims, ctx) if verify_claims else []
        for observation in supplemental_observations:
            region_claims = observation.pop("_claim_objects")
            region_verdicts = verifier.verify(region_claims, ctx) if verify_claims else []
            by_record = {v.claim.record_id: v for v in region_verdicts}
            observation["claims"] = [
                {"claim": claim.to_dict(),
                 "verification": by_record[claim.record_id].to_dict() if claim.record_id in by_record else None,
                 "verification_status": by_record[claim.record_id].status if claim.record_id in by_record else "not_inspected",
                 "independent_evidence_available": bool(by_record.get(claim.record_id) and by_record[claim.record_id].verified)}
                for claim in region_claims]
            observation["claim_counts"] = {
                status: sum(1 for v in region_verdicts if v.status == status)
                for status in (SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED)}
            observation["verification_note"] = (
                "Crop captions are hypotheses from the same generator family as the global caption and are not independent verification. "
                "Only the separately listed original-image evidence is counted; support values are uncalibrated."
            )
        collected_crn_features: List[Dict[str, Any]] = []
        if self.cfg.enable_tavci and verify_claims and self.cfg.deep_learning_ranker is not None:
            targeted_selection, eligible_target_pool = self.cfg.deep_learning_ranker.rank_targeted_claims(
                trajectories=tavci_trajectories, original_verdicts=orig_verdicts,
                limit=self.cfg.tavci_targeted_claim_limit, detections=dets, matcher=self.matcher,
                original_claims=orig_claims, all_views=["original", *requested_tavci],
                detector_available=bool(dets) or bool(self.cfg.tavci_use_grounder and self.tb.grounder is not None),
                ocr_text=ocr_text)
        else:
            targeted_selection, eligible_target_pool = (rank_targeted_claims(
                tavci_trajectories, orig_verdicts, self.cfg.tavci_targeted_claim_limit,
                detections=dets, matcher=self.matcher, original_claims=orig_claims,
                strategy=self.cfg.tavci_selector_strategy,
                weights=self.cfg.tavci_selector_weights or None,
                random_seed=self.cfg.tavci_random_seed)
                if self.cfg.enable_tavci and verify_claims else ([], []))
        if self.cfg.collect_crn_features and self.cfg.enable_tavci and verify_claims:
            from research.TAVCI_Deep_Learning.integration import collect_standard_tavci_features
            collected_crn_features = collect_standard_tavci_features(
                trajectories=tavci_trajectories, original_verdicts=orig_verdicts,
                eligible_target_pool=eligible_target_pool, detections=dets, matcher=self.matcher,
                original_claims=orig_claims, all_views=["original", *requested_tavci],
                detector_available=bool(dets) or bool(self.cfg.tavci_use_grounder and self.tb.grounder is not None),
                ocr_text=ocr_text,
                degradation=(self.cfg.crn_degradation_context or
                             getattr(self.cfg.deep_learning_ranker, "last_degradation", None)))
        targeted_verdicts: Dict[str, ClaimVerdict] = {}
        targeted_inspection_calls = 0
        targeted_inspection_attempts = 0
        targeted_inspection_requests_invoked = 0
        targeted_inspection_api_successes = 0
        targeted_inspection_completed = 0
        targeted_inspection_skipped = 0
        targeted_inspection_failed = 0
        targeted_inspection_resolved = 0
        targeted_inspection_no_new_evidence = 0
        targeted_budget_start_calls = self.tb.usage.n_calls
        targeted_budget_stop_calls = self.tb.usage.n_calls
        planned_targeted_cap = min(overall_safety_limit if overall_safety_limit is not None else
                                   targeted_budget_start_calls + int(targeted_call_budget or 0),
                                   targeted_budget_start_calls + max(0, int(targeted_call_budget or 0)))
        targeted_call_cap_enforced = max(0, planned_targeted_cap - targeted_budget_start_calls)
        if targeted_selection and verify_claims:
            global_claims_for_association = [claim for view_claims in claims_by_candidate.values()
                                             for claim in view_claims]
            base_limit = self.tb.usage.max_calls
            targeted_start_calls = self.tb.usage.n_calls
            targeted_budget_start_calls = targeted_start_calls
            actual_targeted_cap = min(overall_safety_limit if overall_safety_limit is not None else targeted_start_calls + int(targeted_call_budget or 0),
                                      targeted_start_calls + max(0, int(targeted_call_budget or 0)))
            targeted_call_cap_enforced = max(0, actual_targeted_cap - targeted_start_calls)
            self.tb.usage.max_calls = actual_targeted_cap
            try:
                # Selection, ranking and all generator-dependent candidate work
                # are complete before Standard CPU cross-model mode releases the
                # generator. Only selected claims and the original image remain
                # for target inspection; verifier output never feeds selection.
                sequential_release_error = None
                if (targeted_selection and self.tb.standard_cpu_mode
                        and self.cfg.verification_strategy == "cross_model"):
                    try:
                        self.tb.release_generator_for_verifier()
                    except Exception as exc:  # preserve generation/selection outputs; do not load a verifier
                        sequential_release_error = f"{type(exc).__name__}: {exc}"
                        self.tb.notes.append("cross-model verifier was not loaded because generator release was not confirmed: "
                                             + sequential_release_error)
                        for failed_item in targeted_selection:
                            failed_item.update(inspection_status="generator_release_failed",
                                inspection_ran=False, inspection_attempted=False,
                                inspection_completed=False, calls_used=0,
                                inspection_error=sequential_release_error,
                                inspection_note="verifier loading was refused because sequential generator release was not confirmed")
                            targeted_inspection_failed += 1
                if sequential_release_error is None:
                    verifier._targeted_inspection_phase = True
                    development_batch_by_record: Dict[str, Dict[str, Any]] = {}
                    if development_active and targeted_selection:
                        dependency_rows: Dict[str, Dict[str, Any]] = {}
                        for selected_item in targeted_selection:
                            selected_claim = selected_item["claim"]
                            subject_dependency = (verifier.resolve_subject_dependency(
                                selected_claim, global_claims_for_association, ctx)
                                if selected_claim.kind in {"attribute", "action", "relation", "count"} else None)
                            object_dependency = (verifier.resolve_object_dependency(
                                selected_claim, global_claims_for_association, ctx)
                                if selected_claim.kind in {"action", "relation"} else None)
                            selected_item["dependency_schema_version"] = 2
                            selected_item["subject_dependency"] = subject_dependency
                            selected_item["object_dependency"] = object_dependency
                            dependency_rows[selected_claim.record_id] = {
                                "subject_dependency": subject_dependency,
                                "object_dependency": object_dependency}
                        batch_condition = self.cfg.tavci_condition_id or {
                            "tavci": "E", "uncertainty_only": "F", "random": "G",
                            "all_eligible": "H"}.get(self.cfg.tavci_selector_strategy,
                                                         self.cfg.tavci_selector_strategy)
                        batch_start = self.tb.usage.n_calls
                        try:
                            inspect_batch = (
                                verifier.inspect_targets_observation_first_batch
                                if lightweight_development and development_policy["verification"].get(
                                    "assessment_method") == OBSERVATION_FIRST_POLICY_ID
                                else verifier.inspect_targets_batch)
                            batch_rows = inspect_batch(
                                [row["claim"] for row in targeted_selection], ctx,
                                condition_id=batch_condition, run_uuid=run_uuid,
                                dependencies=dependency_rows,
                                max_claims=int(development_policy["verification"]["max_claims_per_batch"]))
                        except Exception as exc:  # keep captions; fail closed without inventing evidence
                            batch_rows = []
                            self.tb.notes.append("Development target batch failed before producing evidence: "
                                                 + f"{type(exc).__name__}: {short(str(exc), 180)}")
                        batch_call_delta = max(0, self.tb.usage.n_calls - batch_start)
                        if batch_rows:
                            targeted_inspection_requests_invoked += int(any(
                                row.get("operation", {}).get("target_specific_request_invoked")
                                for row in batch_rows))
                            targeted_inspection_api_successes += batch_call_delta
                            targeted_inspection_calls += batch_call_delta
                            for batch_index, batch_row in enumerate(batch_rows):
                                operation_row = dict(batch_row.get("operation") or {})
                                operation_row["claim_verdict"] = batch_row.get("claim_verdict")
                                operation_row["batch_model_call_count"] = batch_call_delta if batch_index == 0 else 0
                                development_batch_by_record[batch_row["claim"].record_id] = operation_row
                        else:
                            for selected_item in targeted_selection:
                                development_batch_by_record[selected_item["claim"].record_id] = {
                                    "status": "batch_setup_failed", "execution_status": "batch_setup_failed",
                                    "inspection_completed": False, "target_specific_request_invoked": False,
                                    "target_specific_request_sent": False, "successful_target_specific_calls": 0,
                                    "error": "batch verifier did not return an operation record",
                                    "machine_verdict": None}
                    for item in targeted_selection:
                        claim = item["claim"]
                        subject_dependency = (verifier.resolve_subject_dependency(
                            claim, global_claims_for_association, ctx)
                            if claim.kind in {"attribute", "action", "relation", "count"} else None)
                        object_dependency = (verifier.resolve_object_dependency(
                            claim, global_claims_for_association, ctx)
                            if claim.kind in {"action", "relation"} else None)
                        item["dependency_schema_version"] = 2
                        item["subject_dependency"] = subject_dependency
                        item["object_dependency"] = object_dependency
                        if not development_active and usage_left(self.tb) == 0:
                            item.update(inspection_status="skipped_budget", inspection_ran=False,
                                        inspection_attempted=False, inspection_completed=False, calls_used=0,
                                        inspection_note="target was prioritized but the remaining call budget was exhausted")
                            targeted_inspection_skipped += 1
                            continue
                        before = self.tb.usage.n_calls
                        inspection_started = time.perf_counter()
                        targeted_inspection_attempts += 1
                        item.update(inspection_status="attempted", inspection_ran=False,
                                    inspection_attempted=True, inspection_completed=False, calls_used=0)
                        condition_id = self.cfg.tavci_condition_id or {
                            "tavci": "E", "uncertainty_only": "F", "random": "G",
                            "all_eligible": "H"}.get(self.cfg.tavci_selector_strategy,
                                                         self.cfg.tavci_selector_strategy)
                        if development_active:
                            operation = development_batch_by_record.get(claim.record_id, {
                                "status": "missing_batch_result", "execution_status": "missing_batch_result",
                                "inspection_completed": False, "target_specific_request_invoked": False,
                                "target_specific_request_sent": False, "successful_target_specific_calls": 0,
                                "error": "batch response row was unavailable", "machine_verdict": None})
                        else:
                            operation = verifier.inspect_target(claim, ctx, condition_id=condition_id,
                                                                run_uuid=run_uuid,
                                                                subject_dependency=subject_dependency,
                                                                object_dependency=object_dependency)
                        item["condition_id"] = condition_id
                        item["image_sha256"] = operation.get("image_sha256")
                        item["run_uuid"] = operation.get("run_uuid")
                        item["original_image_identity"] = {
                            "image_sha256": operation.get("image_sha256"),
                            "original_image_identity_schema": operation.get("original_image_identity_schema"),
                            "original_image_identity_sha256": operation.get("original_image_identity_sha256"),
                            "image_width": operation.get("image_width"),
                            "image_height": operation.get("image_height"),
                            "image_color_representation": operation.get("image_color_representation"),
                            "original_image_context_id": operation.get("original_image_context_id"),
                        }
                        inspection_verdict = operation.pop("claim_verdict", None)
                        item["inspection_operation"] = operation
                        if not development_active:
                            targeted_inspection_requests_invoked += int(operation.get("target_specific_request_invoked", False))
                            targeted_inspection_api_successes += int(operation.get("successful_target_specific_calls", 0))
                        calls_used = (int(operation.get("batch_model_call_count", 0))
                                      if development_active else max(0, self.tb.usage.n_calls - before))
                        if not development_active:
                            targeted_inspection_calls += calls_used
                        item["calls_used"] = calls_used
                        item["inspection_latency_ms"] = round((time.perf_counter() - inspection_started) * 1000.0, 3)
                        item["inspection_completed"] = bool(operation.get("inspection_completed"))
                        # Preserve unknown transport state when a provider fails
                        # after invocation but before it can confirm transmission.
                        item["inspection_ran"] = operation.get("target_specific_request_sent")
                        item["inspection_resolved"] = False  # model output is not human ground truth
                        item["inspection_status"] = operation.get("status", "provider_failed")
                        item["inspection_note"] = operation.get("error") or (
                            f"target-specific original-image assessment completed with machine verdict "
                            f"{operation.get('machine_verdict')}; this is not human ground truth")
                        if item["inspection_completed"]:
                            targeted_inspection_completed += 1
                            item["verdict"] = inspection_verdict
                            if inspection_verdict is not None:
                                targeted_verdicts[claim.assertion_key] = inspection_verdict
                        elif item["inspection_status"] == "budget_exhausted":
                            targeted_inspection_skipped += 1
                        else:
                            targeted_inspection_failed += 1
            finally:
                verifier._targeted_inspection_phase = False
                self.tb.usage.max_calls = candidate_call_limit
                targeted_budget_stop_calls = self.tb.usage.n_calls

        for key, cap in captions.items():
            claims = claims_by_candidate.get(key, [])
            if not cap:
                outcomes[key] = CandidateOutcome(key, "", claims, [], 0.0, 0, 0, error="no caption produced")
                continue
            if not verify_claims:
                verdicts = []
            elif key == "original":
                verdicts = orig_verdicts
            elif self.cfg.enable_tavci and key in requested_tavci:
                verdicts = []
                for claim in claims:
                    baseline = next((v for v in orig_verdicts if v.claim.assertion_key == claim.assertion_key), None)
                    target = targeted_verdicts.get(claim.assertion_key)
                    source = target or baseline
                    if source is not None:
                        verdicts.append(ClaimVerdict(claim, source.status, source.verified, source.support,
                                                     source.contradiction, list(source.evidence),
                                                     source.rationale, source.broadened_to))
                    else:
                        verdicts.append(ClaimVerdict(
                            claim, UNCERTAIN, False, 0.0, 0.0, [],
                            "not selected for targeted original-image inspection within the configured claim/call budget"))
            else:
                base_limit = self.tb.usage.max_calls
                if use_legacy_enhancement and key in legacy_keys:
                    self.tb.usage.max_calls = candidate_call_limit
                try:
                    verdicts = verifier.verify(claims, ctx)
                finally:
                    self.tb.usage.max_calls = base_limit
            dep = []
            if key != "original":
                for v in verdicts:
                    in_orig = any(v.claim.assertion_key == o.assertion_key for o in orig_claims)
                    if not in_orig and v.status != SUPPORTED:
                        dep.append(v.claim.text)
            debug = parser_debug_by_candidate.get(key, {})
            outcomes[key] = CandidateOutcome(
                key, cap, claims, verdicts,
                candidate_score(verdicts, self.cfg.unsupported_penalty),
                sum(v.status == SUPPORTED for v in verdicts),
                sum(v.status == UNSUPPORTED for v in verdicts), dep,
                factual_reliability=factual_reliability_summary(
                    verdicts, debug.get("interpretive_candidates", [])),
                caption_quality=assess_caption_quality(cap, claims, debug))
        unexp = unexplained(proposals, [d.box for d in dets])[:3]
        names = verifier.name_regions(ctx, unexp) if (unexp and verify_claims) else {}
        open_world = {"vocabulary_size": len(GENERIC_VOCAB), "novel_terms_queried": (novel if (novel and grounded) else []) + tavci_detector_queries,
                      "novel_terms_not_queried": [] if grounded else novel, "proposals": len(proposals),
                      "unexplained_regions": describe_regions(unexp, names)}
        t["verification"] = (time.perf_counter() - t1) * 1000

        # -- selection (tie -> original) ----------------------------------------------
        evidence_preferred, reason = self._select(outcomes, enhancement_candidate_keys)
        quality_comparison = compare_caption_quality(
            {key: value.caption_quality for key, value in outcomes.items() if value.caption},
            human_preference=self.cfg.human_caption_quality_preference,
            provisional_preference=self.cfg.provisional_caption_quality_preference,
            human_preference_provenance=self.cfg.human_caption_quality_preference_provenance)
        evidence_eligible = {key for key, value in outcomes.items()
                             if value.score_components.get("eligible") is True}
        evidence_reason = reason
        final_selection = resolve_final_selection(evidence_preferred, evidence_reason,
                                                  self.cfg.human_caption_quality_preference,
                                                  sorted(evidence_eligible))
        sel = final_selection["selected"]
        human_quality_note = None
        if self.cfg.human_caption_quality_preference:
            if final_selection["human_preference_applied"]:
                human_quality_note = "caller-supplied preference applied within evidence-eligible candidates; provenance remains unverified"
            else:
                human_quality_note = ("caller-supplied quality preference was not applied because that candidate is not in the "
                                      "factual evidence-eligible set")
        final_selection_changed = final_selection["changed_by_human_preference"]
        reason = final_selection["final_selection_rationale"]
        selection_axes = build_selection_axes(evidence_preferred, quality_comparison, sel,
                                              self.cfg.human_caption_quality_preference)
        selection_axes.update({"evidence_selector_rationale": final_selection["evidence_selector_rationale"],
                               "final_selection_rationale": final_selection["final_selection_rationale"],
                               "human_preference_changed_selection": bool(final_selection_changed and human_quality_note),
                               "human_preference_provenance": dict(self.cfg.human_caption_quality_preference_provenance or {}),
                               "human_preference_provenance_status": (
                                   "not_supplied" if not self.cfg.human_caption_quality_preference else
                                   ("caller_supplied_provenance_metadata_unverified"
                                    if self.cfg.human_caption_quality_preference_provenance else
                                    "unverified_caller_supplied")),
                               "provenance_metadata_supplied": bool(self.cfg.human_caption_quality_preference_provenance),
                               "annotation_record_verified": False,
                               "verified_locked_adjudication": False})
        if human_quality_note:
            selection_axes["human_quality_preference_note"] = human_quality_note
        if quality_comparison.get("status") == "provisional_uncalibrated_diagnostic_preference":
            reason += (" Caption-quality diagnostics provisionally prefer `" +
                       str(quality_comparison.get("preferred_candidate")) +
                       "`, but this uncalibrated diagnostic did not override the evidence-gated final choice.")
            selection_axes["final_selection_rationale"] = reason
        chosen = outcomes.get(sel) or CandidateOutcome("original", "", [], [], 0.0, 0, 0)
        verdicts = chosen.verdicts
        ledger = build_ledger(verdicts)

        # -- decision / abstention -------------------------------------------------------
        imp_unsup = sum(1 for v in verdicts if v.status == UNSUPPORTED and v.claim.importance == "high")
        dis = None
        if self.tb.independent_verifier() is not None and verdicts:
            dis = sum(v.status == UNSUPPORTED for v in verdicts) / len(verdicts)
        sig = AnalysisSignals(len(verdicts), chosen.n_supported, chosen.n_unsupported, imp_unsup,
                              sum(1 for v in verdicts if not v.verified), dis, visual_complexity(original),
                              original.width * original.height / 1e6,
                              None if usage_left(self.tb) is None else usage_left(self.tb), mode.name)
        decision = decide_next(sig) if verify_claims else RouteDecision("accept", ["verification disabled in this mode"])
        abstained = decision.action == "abstain"

        # -- outputs -----------------------------------------------------------------------
        vlevel = self.tb.verification_level(verify_claims)
        if self.cfg.verification_strategy:
            vlevel.update({
                "strategy": self.cfg.verification_strategy,
                "verifier_model_id": (self.cfg.verification_model_id or
                                       getattr(self.tb.verifier, "registry_key", getattr(self.tb.verifier, "model_id", None))),
                "prompt_version": self.cfg.verification_prompt_version or getattr(
                    self.tb, "verification_prompt_version", ""),
                "sequential_model_loading": bool(self.cfg.verification_sequential_model_loading),
                "selection_independent": True,
                "prediction_is_human_ground_truth": False,
            })
        caveats = ["Support values are uncalibrated evidence strengths, not probabilities.", vlevel["statement"]] + list(self.tb.notes[n_notes0:])
        if not verify_claims:
            caveats.append("Claim verification is disabled in this mode.")
        if open_world["unexplained_regions"]:
            nm = sum(1 for r in open_world["unexplained_regions"] if r["verifier_name"])
            caveats.append(f"{len(open_world['unexplained_regions'])} salient region(s) are not covered by any claim "
                           f"({nm} named by the independent verifier, unconfirmed; the rest unidentified). Class-agnostic proposals are crude.")
        if open_world["novel_terms_queried"]:
            caveats.append("Words outside the detector vocabulary were checked with prompted detector queries (weak evidence): "
                           + ", ".join(open_world["novel_terms_queried"]))
        models = self.tb.active_models()
        inp = RenderInput(verdicts, route.category, ocr_text or "", specialist, abstained, caveats, models,
                          chosen.caption, sel, reason, vlevel)
        tavci_keys = ["original", *requested_tavci] if self.cfg.enable_tavci else []
        tavci_candidates = {k: outcomes[k] for k in tavci_keys if k in outcomes}
        # Preserve provenance for every captioned candidate, including legacy
        # enhancement candidates in condition B, not only TAVCI view transforms.
        tavci_transforms = dict(transformation_records)
        tavci_selected = sel if sel in tavci_candidates else ("original" if "original" in tavci_candidates else "")
        experiment_config = experiment_configuration(
            self.tb, inference_mode=mode.name, image_size=original.size,
            enable_tavci=self.cfg.enable_tavci, transformations=tavci_transforms,
            tavci_call_budget=(self.cfg.targeted_inspection_call_budget if self.cfg.targeted_inspection_call_budget is not None
                               else self.cfg.tavci_extra_call_budget),
            tavci_candidate_call_budget=(self.cfg.tavci_candidate_extra_call_budget if self.cfg.targeted_inspection_call_budget is not None
                                         else self.cfg.tavci_extra_call_budget),
            target_limit=self.cfg.tavci_targeted_claim_limit,
            verification_config=self.cfg.verifier,
            base_call_budget=self.cfg.base_call_budget or mode.max_calls,
            verify_claims=verify_claims,
            enhancement_candidate_policy=enhancement_policy if self.cfg.enable_enhancement else "never",
            enhancement_extra_call_budget=(max(0, int(self.cfg.enhancement_extra_call_budget))
                                           if self.cfg.enable_enhancement and enhancement_policy != "never" else 0),
            enhancement_candidate_keys=sorted(enhancement_candidate_keys),
            tavci_view_keys=tavci_keys)
        experiment_config["analysis_run_id"] = run_uuid
        experiment_config["analysis_input_signature"] = self.cfg.analysis_input_signature or None
        experiment_config["source_fingerprint"] = source_fingerprint
        experiment_config["development_execution_profile"] = development_profile
        if self.cfg.verification_strategy:
            experiment_config["verification"] = {
                "strategy": self.cfg.verification_strategy,
                "verifier_model_id": (self.cfg.verification_model_id or
                                       getattr(self.tb.verifier, "registry_key", getattr(self.tb.verifier, "model_id", None))),
                "prompt_version": self.cfg.verification_prompt_version or getattr(
                    self.tb, "verification_prompt_version", ""),
                "sequential_model_loading": bool(self.cfg.verification_sequential_model_loading),
                "selection_independent": True,
                "model_predictions_are_human_labels": False,
                "sequential_lifecycle": list(self.tb.sequential_verification_events),
            }
        selector_strategy = ("deep_learning_crn" if self.cfg.deep_learning_ranker is not None
                             else self.cfg.tavci_selector_strategy)
        experiment_config["selector"] = {
            "algorithm_id": ("tavci-crn-priority" if self.cfg.deep_learning_ranker is not None
                             else SELECTOR_ALGORITHM_ID),
            "algorithm_version": ("1.0.0" if self.cfg.deep_learning_ranker is not None
                                  else SELECTOR_ALGORITHM_VERSION),
            "strategy": selector_strategy,
            "weights": ({} if self.cfg.deep_learning_ranker is not None else
                        dict(self.cfg.tavci_selector_weights) if self.cfg.tavci_selector_weights else
                        dict(DEFAULT_UNCERTAINTY_WEIGHTS if self.cfg.tavci_selector_strategy == "uncertainty_only"
                             else DEFAULT_SELECTOR_WEIGHTS)),
            "tie_breaking": "priority descending then stable claim record ID ascending; random uses seeded shuffle of assertion-key-sorted pool",
            "target_claim_limit_k": int(self.cfg.tavci_targeted_claim_limit),
            "targeted_call_budget": int(targeted_call_budget or 0),
            "condition_id": self.cfg.tavci_condition_id,
            "claim_parser_version": CLAIM_PARSER_VERSION,
            "target_inspection_policy_version": TARGET_INSPECTION_POLICY_VERSION,
            "candidate_caption_overflow_budget": int(self.cfg.tavci_candidate_extra_call_budget if self.cfg.targeted_inspection_call_budget is not None
                                                       else self.cfg.tavci_extra_call_budget),
            "random_seed": self.cfg.tavci_random_seed,
        }
        tavci = build_tavci_report(tavci_candidates, tavci_selected, tavci_transforms, self.matcher,
                                   simulated=inp.simulated, targeted_selection=targeted_selection,
                                   experiment_config=experiment_config,
                                   claim_extraction_debug=self.extractor.debug_records,
                                   enabled=self.cfg.enable_tavci,
                                   eligible_target_pool=eligible_target_pool)
        if self.cfg.deep_learning_ranker is not None:
            experiment_config["deep_learning"] = self.cfg.deep_learning_ranker.provenance()
            tavci["experiment_config"] = experiment_config
            tavci["deep_learning"] = {
                **self.cfg.deep_learning_ranker.provenance(),
                "degradation_analysis": self.cfg.deep_learning_ranker.last_degradation,
                "claim_feature_schema": "tavci-crn-features-v2",
                "claim_error_probability_semantics": (
                    "temperature-calibrated model estimate; not verification evidence"
                    if self.cfg.deep_learning_ranker.probability_calibrated
                    else "uncalibrated sigmoid score; not a probability or verification evidence"),
            }
        if self.cfg.collect_crn_features:
            from research.TAVCI_Deep_Learning.features import FEATURE_SCHEMA
            experiment_config["crn_feature_collection"] = {
                "enabled": True, "feature_schema": FEATURE_SCHEMA,
                "checkpoint_independent": self.cfg.deep_learning_ranker is None,
                "preinspection_only": True, "human_labels_included": False,
                "rows_collected": len(collected_crn_features),
                "degradation_context_source": (self.cfg.crn_degradation_context.get("model_kind")
                                                if self.cfg.crn_degradation_context else "missing_unknown"),
            }
            tavci["experiment_config"] = experiment_config
            tavci["preinspection_feature_collection"] = {
                "feature_schema": FEATURE_SCHEMA, "rows": collected_crn_features,
                "label_status": "unlabelled_features_only; human review required",
                "input_timing": "after original evidence and captions; before targeted inspection and final reconstruction",
                "ground_truth_corruption_labels_used": False,
                "post_inspection_verdicts_used": False,
                "final_reconstruction_used": False,
            }
        if self.cfg.verification_strategy:
            tavci["verification_configuration"] = {
                "strategy": self.cfg.verification_strategy,
                "verifier_model_id": (self.cfg.verification_model_id or
                                       getattr(self.tb.verifier, "registry_key", getattr(self.tb.verifier, "model_id", None))),
                "prompt_version": self.cfg.verification_prompt_version or getattr(
                    self.tb, "verification_prompt_version", ""),
                "sequential_model_loading": bool(self.cfg.verification_sequential_model_loading),
                "selection_independent": True,
                "human_ground_truth": False,
                "sequential_lifecycle": list(self.tb.sequential_verification_events),
            }
        call_summary = self.tb.usage.summary()
        tavci["inspection_accounting"] = {
            "prioritized": len(targeted_selection), "attempted": targeted_inspection_attempts,
            "request_invocations": targeted_inspection_requests_invoked,
            "successful_target_specific_calls": targeted_inspection_api_successes,
            "completed": targeted_inspection_completed, "resolved": targeted_inspection_resolved,
            "skipped": targeted_inspection_skipped, "failed": targeted_inspection_failed,
            "no_new_evidence": targeted_inspection_no_new_evidence,
            "maximum_targeted_call_budget": int(targeted_call_cap_enforced),
            "targeted_call_budget_start_count": int(targeted_budget_start_calls),
            "targeted_call_budget_stop_count": int(targeted_budget_stop_calls),
            "actual_targeted_calls": targeted_inspection_calls,
            "skipped_or_failed": targeted_inspection_skipped + targeted_inspection_failed,
            "model_calls": call_summary.get("targeted_inspection_calls", 0),
            "claim_verification_calls": call_summary.get("claim_verification_calls", 0),
            "note": "Prioritization is not an inspection. Model calls count only calls actually recorded by UsageTracker.",
        }
        tavci["target_inspection_preflight"] = verifier.target_inspection_preflight()
        tavci["selection_axes"] = selection_axes
        tavci["implementation_versions"] = {
            "claim_parser": CLAIM_PARSER_VERSION,
            "target_inspection_policy": TARGET_INSPECTION_POLICY_VERSION,
        }
        tavci["candidate_claim_scope"] = "Global candidate captions only; supplemental region captions are reported separately."
        tavci["original_evidence_context"] = {**evidence_context,
            "sha256": evidence_context_sha256,
            "independence_note": "Original-image detector/OCR/model evidence is shared context; transformed views are not evidence and selector strategy did not choose detector queries."}
        tavci["original_evidence_context_sha256"] = evidence_context_sha256
        tavci["trusted_original_detection_context_id"] = trusted_original_image_context.context_id
        tavci["trusted_original_detection_context_schema_version"] = 2
        tavci["original_image_identity"] = trusted_original_image_context.target_identity_snapshot()
        tavci["global_candidate_claim_counts"] = {
            key: {"claims": len(outcome.claims), "verdicts": {
                status: sum(1 for v in outcome.verdicts if v.status == status)
                for status in (SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED)}}
            for key, outcome in outcomes.items()}
        tavci["supplemental_region_claim_counts"] = {
            row["view_id"]: {"claims": row.get("claim_count", 0),
                             "verdicts": row.get("claim_counts", {})}
            for row in supplemental_observations}
        tavci["supplemental_region_observations"] = supplemental_observations
        tavci["enhancement_selection"] = {
            "policy": enhancement_policy if self.cfg.enable_enhancement else "never",
            "candidate_keys": sorted(enhancement_candidate_keys), "selected": sel,
            "reason": reason,
            "improvement_status": ("evidence_supported_preference_not_human_validated" if sel != "original" else
                                   "inconclusive" if not enhancement_candidate_keys or vlevel.get("level") != "independent_vlm" else
                                   "not_established"),
            "score_components": {k: o.score_components for k, o in outcomes.items()},
        }
        from .model_assisted_output import build_model_assisted_expanded_output
        model_assisted_expanded_output = build_model_assisted_expanded_output(
            chosen.caption, tavci.get("targeted_inspections", []),
            original_image_context=trusted_original_image_context)
        caption_reconstruction = None
        if self.cfg.development_caption_reconstruction:
            if self.cfg.verification_strategy != "self":
                caption_reconstruction = {
                    "text": "", "status": "disabled_for_verification_strategy",
                    "policy_id": RECONSTRUCTION_POLICY, "model_assisted": False,
                    "human_verified": False,
                    "reason": "Phase 26 reconstruction is enabled only for Standard self-verification; cross-model mode is deferred.",
                }
                execution_provenance["reconstruction_execution_status"] = "disabled_for_verification_strategy"
            else:
                try:
                    reconstructed = reconstruct_caption(
                        orig_caption, sel, outcomes, enabled=True,
                        targeted_assessments=list(targeted_verdicts.values()),
                        original_image_context=trusted_original_image_context)
                    caption_reconstruction = reconstructed.to_dict()
                except Exception as exc:  # preserve both raw captions and report the policy failure
                    caption_reconstruction = {
                        "text": "", "status": "reconstruction_failed", "policy_id": RECONSTRUCTION_POLICY,
                        "content_plan": {}, "validation": {"status": "not_run"},
                        "reason": f"{type(exc).__name__}: {short(str(exc), 240)}",
                        "model_assisted": False, "human_verified": False,
                    }
                caption_reconstruction["execution_provenance"] = {
                    "analysis_run_id": run_uuid,
                    "analysis_input_signature": self.cfg.analysis_input_signature or None,
                    "policy_id": RECONSTRUCTION_POLICY,
                    "extractor_id": DEVELOPMENT_EXTRACTION_POLICY,
                    "extraction_execution_status": development_extraction_debug.get("execution_status"),
                    "extraction_reason": development_extraction_debug.get("reason"),
                    "extraction_model_calls": development_extraction_debug.get("model_call_count", 0),
                    "target_verification_strategy": "batched_original_image_self_assessment",
                    "target_batch_call_count": int(call_summary.get("targeted_inspection_calls", 0)),
                    "source_fingerprint": source_fingerprint,
                    "human_ground_truth": False,
                }
                execution_provenance["reconstruction_execution_status"] = caption_reconstruction.get("status", "failed")
                generator = self.tb.generator
                verifier_model = self.tb.verifier
                caption_reconstruction.update({
                    "original_caption_preserved": orig_caption,
                    "selected_candidate": sel,
                    "selected_candidate_caption_preserved": chosen.caption,
                    "provenance": {
                        "generator_model_id": getattr(generator, "model_id", ""),
                        "generator_revision": getattr(generator, "revision", None),
                        "generator_checkpoint_identity": dict(getattr(generator, "checkpoint_identity", {}) or {}),
                        "verifier_model_id": getattr(verifier_model, "model_id", ""),
                        "verifier_revision": getattr(verifier_model, "revision", None),
                        "verification_strategy": "self",
                        "verification_prompt_version": (self.cfg.verification_prompt_version or
                                                         getattr(self.tb, "verification_prompt_version", "")),
                        "self_verification_is_independent": False,
                        "self_verification_is_human_ground_truth": False,
                        "original_image_identity": trusted_original_image_context.target_identity_snapshot(),
                        "candidate_transformations": dict(transformation_records),
                        "analysis_run_id": run_uuid,
                        "source_fingerprint": source_fingerprint,
                    },
                })
                experiment_config["caption_reconstruction"] = {
                    "enabled": True, "policy_id": RECONSTRUCTION_POLICY,
                    "claim_extraction_policy_id": DEVELOPMENT_EXTRACTION_POLICY,
                    "realization": "deterministic evidence-plan templates; no additional model call",
                    "verification_strategy": "self",
                    "self_verification_is_independent_evidence": False,
                    "historical_candidate_outputs_preserved": True,
                    "analysis_run_id": run_uuid,
                    "extraction_execution_status": development_extraction_debug.get("execution_status"),
                    "reconstruction_execution_status": caption_reconstruction.get("status"),
                    "source_fingerprint": source_fingerprint,
                    "model_predictions_are_human_labels": False,
                }
        tavci["analysis_run_id"] = run_uuid
        tavci["development_pipeline_provenance"] = execution_provenance
        if development_active:
            tavci["development_extraction"] = development_extraction_debug
            tavci.setdefault("implementation_versions", {})["claim_parser"] = DEVELOPMENT_EXTRACTION_POLICY
            tavci["implementation_versions"]["caption_reconstruction"] = RECONSTRUCTION_POLICY
            tavci["implementation_versions"]["target_inspection_prompt"] = development_policy["verification"]["prompt_version"]
        outputs: Dict[str, str] = {}
        audits: Dict[str, Any] = {}
        for f in self.cfg.formats:
            if self.cfg.use_writer and f != "technical":
                outputs[f], audits[f] = render_with_writer(inp, f, self.tb)
            else:
                outputs[f] = render(inp, f)
        t["total"] = (time.perf_counter() - t0) * 1000
        experiment_config["supplemental_region_caption_limit_by_mode"] = int(mode.max_regions + mode.max_tiles)
        experiment_config["supplemental_region_views_planned"] = sum(v.kind in ("region", "tile") for v in views)
        experiment_config["supplemental_region_caption_calls"] = int(call_summary.get("supplemental_region_caption_calls", 0))
        experiment_config["supplemental_region_budget_note"] = (
            "Region/tile caption count is separately limited by the selected mode; calls consume the base per-image call budget, not TAVCI targeted-inspection budget.")
        return UnderstandingResult(mode.name, route, sel, reason, outcomes, dets, [v.to_dict() for v in views], ocr, specialist, ledger,
                                   outputs, audits, decision, abstained, self.tb.usage.summary(), models, list(self.tb.notes),
                                   inp.simulated or ledger["simulated"], t, verification=vlevel, memory=self.tb.memory_report(), open_world=open_world,
                                   tavci=tavci, model_assisted_expanded_output=model_assisted_expanded_output,
                                   caption_reconstruction=caption_reconstruction,
                                   experiment_config=experiment_config,
                                   supplemental_region_observations=supplemental_observations,
                                   view_images={k: images[k] for k in images},
                                   selection_axes=selection_axes,
                                   execution_provenance=execution_provenance)

    def _defer_vlm_ocr(self, route: TaskRoute, mode: ModeBudget) -> bool:
        """VLM-based OCR through a *different local* model must wait for the verifier phase when models are sequenced."""
        tb = self.tb
        if self.cfg.verification_strategy in {"self", "cross_model"}:
            # The target verifier must not contribute pre-selection OCR evidence.
            return False
        if tb.residency is None or tb.ocr is not None or not (mode.specialists and route.specialist):
            return False
        v = tb.independent_verifier()
        return v is not None and getattr(v, "local", False) and v is not tb.generator

    # ------------------------------------------------------------------ #
    @staticmethod
    def _pixel_sha256(image: Image.Image) -> str:
        return hashlib.sha256(np.ascontiguousarray(np.asarray(image.convert("RGB"))).tobytes()).hexdigest()

    def _detail_observations(self, views: Sequence[View], original_image_hash: str) -> List[Dict[str, Any]]:
        """Keep generator-produced crops and their hypotheses outside global candidate claims."""
        observations: List[Dict[str, Any]] = []
        for v in views:
            if v.kind not in ("tile", "region"):
                continue
            cap = self._caption(v.image, DETAIL_PROMPT, f"detail_caption:{v.id}")
            claims = (self.extractor.extract(cap, "original")
                      if cap and not self.cfg.development_caption_reconstruction else [])
            for index, claim in enumerate(claims, 1):
                claim.id = f"{v.id}_c{index}"
                claim.candidate = "original"
                claim.view_id = v.id
                claim.source_type = "supplemental_region_caption"
                claim.source_image_hash = self._pixel_sha256(v.image)
                claim.source_model = self.tb.generator.model_id
                claim.crop_coordinates = v.box.to_list()
            observations.append({
                "candidate": "original", "view_id": v.id,
                "source_type": "supplemental_region_caption",
                "crop_coordinates": v.box.to_list(), "source_image_hash": self._pixel_sha256(v.image),
                "original_image_hash": original_image_hash,
                "source_view": "original_image_crop", "source_model": self.tb.generator.model_id,
                "generated_caption": cap, "claim_count": len(claims),
                "claims": [], "_claim_objects": claims,
            })
        return observations

    def _same_claim(self, a: Claim, b: Claim) -> bool:
        if a.kind != b.kind:
            return False
        return (self.matcher.agreement(a.value or a.subject, b.value or b.subject) >= 0.8
                and (not a.subject or not b.subject or self.matcher.agreement(a.subject, b.subject) >= 0.8)
                and (not a.object or not b.object or self.matcher.agreement(a.object, b.object) >= 0.8))

    def _select(self, outcomes: Dict[str, CandidateOutcome], enhancement_keys: Optional[Sequence[str]] = None) -> Tuple[str, str]:
        orig = outcomes.get("original")
        if orig is None or not orig.caption:
            allowed = set(enhancement_keys or outcomes)
            ok = {k: o for k, o in outcomes.items() if o.caption and k in allowed}
            if not ok:
                return "original", "no candidate produced a caption"
            best = max(ok, key=lambda k: ok[k].score)
            return best, "the original caption failed; best available candidate"
        allowed = set(enhancement_keys or ()) - {"original"}
        candidates = {k: o for k, o in outcomes.items() if k in allowed and o.caption}
        if not candidates:
            return "original", "No reliable enhancement improvement established; original retained."

        # Compare aligned semantic slots, not phrase counts or raw caption length.
        # Each occurrence keeps its own exact-image verdict; group alignment is used
        # only to measure retention and newly supported detail.
        claims_by_view = {k: o.claims for k, o in outcomes.items() if k == "original" or k in candidates}
        trajectories, _ = align_claims(claims_by_view, self.matcher)
        slot_status: Dict[str, Dict[str, str]] = {}
        for trajectory in trajectories:
            per_view: Dict[str, List[ClaimVerdict]] = {}
            for occurrence in trajectory.occurrences:
                outcome = outcomes.get(occurrence.view)
                if outcome is None:
                    continue
                verdict = next((v for v in outcome.verdicts
                                if v.claim.assertion_key == occurrence.claim.assertion_key), None)
                if verdict:
                    per_view.setdefault(occurrence.view, []).append(verdict)
            slot_status[trajectory.group_id] = {}
            for view, verdicts in per_view.items():
                if any(v.verified and v.status == SUPPORTED for v in verdicts):
                    state = SUPPORTED
                elif any(v.verified and v.status == PARTIAL for v in verdicts):
                    state = PARTIAL
                elif any(v.verified and v.status == UNSUPPORTED and
                         v.contradiction >= self.cfg.verifier.tau_contra for v in verdicts):
                    state = UNSUPPORTED
                else:
                    state = UNCERTAIN
                slot_status[trajectory.group_id][view] = state

        original_good = {slot for slot, views in slot_status.items()
                         if views.get("original") in {SUPPORTED, PARTIAL}}
        original_supported = {slot for slot, views in slot_status.items() if views.get("original") == SUPPORTED}
        orig.score_components = {
            "baseline_reference": True, "original_supported_slots": len(original_supported),
            "original_supported_or_partial_slots": len(original_good),
            "decision_reason": "safe reference; retained unless a candidate meets the evidence and coverage thresholds",
        }
        viable: List[Tuple[float, str]] = []
        for key, outcome in candidates.items():
            states = {slot: views.get(key, "absent") for slot, views in slot_status.items()}
            candidate_good = {slot for slot, state in states.items() if state in {SUPPORTED, PARTIAL}}
            new_supported = {slot for slot, state in states.items()
                             if state == SUPPORTED and slot not in original_supported}
            new_partial = {slot for slot, state in states.items()
                           if state == PARTIAL and slot not in original_good}
            lost_supported = original_good - candidate_good
            reliable_contradictions = {slot for slot, state in states.items()
                                       if state == UNSUPPORTED}
            retention = ((len(original_good) - len(lost_supported)) / len(original_good)
                         if original_good else 1.0)
            net = len(new_supported) + 0.5 * len(new_partial) - len(lost_supported) - len(reliable_contradictions)
            # Existing partial support establishes a baseline: one independently
            # supported new facet can qualify, subject to retention and margin.
            required_new = max(1 if original_good else 2, int(np.ceil(max(1.0, self.cfg.switch_margin))))
            meets = (len(new_supported) >= required_new and retention >= 0.8 and net >= self.cfg.switch_margin)
            outcome.score_components = {
                "shared_semantic_slots": len(slot_status),
                "original_supported_slots": len(original_supported),
                "new_supported_slots": len(new_supported),
                "new_partially_supported_slots": len(new_partial),
                "retained_original_supported_slots": len(original_good) - len(lost_supported),
                "lost_original_supported_slots": len(lost_supported),
                "reliable_contradiction_slots": len(reliable_contradictions),
                "original_supported_retention": round(retention, 3),
                "net_evidence_advantage": round(net, 3),
                "required_new_supported_slots": required_new,
                "selection_margin": self.cfg.switch_margin,
                "eligible": meets,
                "decision_reason": ("meets evidence and retention thresholds" if meets else
                                    "does not add enough independently supported detail, retain supported details, or meet the margin"),
            }
            if meets:
                viable.append((net, key))
        if not viable:
            return "original", "No reliable enhancement improvement established; original retained."
        _, best = max(viable, key=lambda pair: (pair[0], pair[1]))
        return best, (f"`{best}` added independently supported semantic detail while retaining at least 80% of "
                      "the original's supported detail. This is an evidence-supported preference, not a human-validated quality improvement.")


def usage_left(tb: Toolbox) -> Optional[int]:
    u = tb.usage
    return None if u.max_calls is None else max(0, u.max_calls - u.n_calls)
