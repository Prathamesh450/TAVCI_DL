"""Strict adapter between research-eligible Phase 27 checkpoints and TAVCI."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .data import image_tensor
from .features import FEATURE_NAMES, FEATURE_SCHEMA, build_crn_features, features_to_array
from .models import CRN, DACNN, DEGRADATION_CLASSES, ENHANCEMENTS, recommended_transformations
from .training import load_checkpoint


ENHANCEMENT_TO_TAVCI = {
    "denoising": "denoised", "sharpening": "sharpened",
    "brightness_contrast": "brightness_contrast", "gamma": "gamma",
}


def _analyze_da_model(model: DACNN, image: Any, *, device: torch.device,
                      benefit_threshold: float, checkpoint_sha256: str | None = None) -> dict[str, Any]:
    tensor = image_tensor(image, size=160).unsqueeze(0).to(device)
    output = model(tensor)
    probs = torch.softmax(output["degradation_logits"], dim=-1)[0].cpu().numpy()
    benefits = output["enhancement_benefit"][0].cpu().numpy()
    benefit_by_name = {name: float(benefits[index]) for index, name in enumerate(ENHANCEMENTS)}
    recommended = recommended_transformations(benefit_by_name, threshold=benefit_threshold)
    return {"model_kind": "da_cnn", "degradation_class": DEGRADATION_CLASSES[int(np.argmax(probs))],
            "degradation_probabilities": {name: float(probs[index]) for index, name in enumerate(DEGRADATION_CLASSES)},
            "degradation_severity": float(output["severity"][0].cpu()),
            "predicted_enhancement_benefits": benefit_by_name,
            "benefit_threshold": benefit_threshold,
            "recommended_enhancements": recommended,
            "recommended_tavci_transformations": [ENHANCEMENT_TO_TAVCI[name] for name in recommended],
            "no_enhancement_recommended": not bool(recommended),
            "benefit_semantics": "predicted equal-weight measured object-F1 and CLIP-score change; not a probability",
            "checkpoint_sha256": checkpoint_sha256}


def attach_preinspection_crn_features(*, pool: Sequence[dict[str, Any]], trajectories: Sequence[Any],
                                      original_verdicts: Sequence[Any], detections: Sequence[Any],
                                      matcher: Any, original_claims: Sequence[Any], all_views: Sequence[str],
                                      detector_available: bool | None = None, ocr_text: str | None = None,
                                      degradation: Mapping[str, Any] | None = None) -> None:
    """Attach only pre-target-inspection CRN inputs to an existing TAVCI pool.

    This function has no learned-checkpoint dependency and is shared by normal
    TAVCI feature collection and the learned CRN runtime.
    """
    trajectory_by_id = {str(getattr(t, "group_id", "")): t for t in trajectories}
    verdict_by_key = {getattr(v.claim, "assertion_key", ""): v for v in original_verdicts}
    context = degradation or {}
    for item in pool:
        claim = item["claim"]
        trajectory = trajectory_by_id.get(str(item.get("group_id", "")))
        if trajectory is None:
            raise ValueError("eligible TAVCI target is missing its claim trajectory")
        features = build_crn_features(
            claim=claim, trajectory=trajectory, all_views=all_views,
            original_claims=original_claims,
            original_verdict=verdict_by_key.get(getattr(claim, "assertion_key", "")),
            detections=detections, matcher=matcher, detector_available=detector_available,
            degradation_type=context.get("degradation_class"),
            degradation_severity=context.get("degradation_severity", 0.0), ocr_text=ocr_text)
        item["preinspection_crn_features"] = features
        item["preinspection_feature_schema"] = FEATURE_SCHEMA
        item["legacy_tavci_priority"] = float(item.get("legacy_tavci_priority", item.get("heuristic_priority", 0.0)))
        item["legacy_tavci_priority_components"] = dict(
            item.get("legacy_tavci_priority_components", item.get("priority_components", {})))


class DAInference:
    """Checkpoint-validated DA-CNN inference without a CRN checkpoint."""

    def __init__(self, model: DACNN, checkpoint: Mapping[str, Any], *, device: str | torch.device,
                 benefit_threshold: float = 0.0, checkpoint_sha256: str | None = None) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.checkpoint = dict(checkpoint)
        self.benefit_threshold = float(benefit_threshold)
        self.checkpoint_sha256 = checkpoint_sha256

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str | torch.device = "cpu",
                         benefit_threshold: float = 0.0, allow_ineligible: bool = False,
                         allow_unmeasured_benefits: bool = False) -> "DAInference":
        path = Path(path).resolve()
        payload = load_checkpoint(path, expected_kind="da_cnn", map_location="cpu",
                                  require_research_eligible=not allow_ineligible)
        if payload.get("benefit_label_count_train", 0) <= 0 and not allow_unmeasured_benefits:
            raise ValueError("DA-CNN checkpoint has no measured enhancement-benefit labels")
        config = payload.get("config", {})
        if (int(config.get("degradation_classes", -1)) != len(DEGRADATION_CLASSES) or
                int(config.get("enhancement_outputs", -1)) != len(ENHANCEMENTS)):
            raise ValueError("DA-CNN checkpoint output dimensions do not match this application")
        model = DACNN(payload["config"]); model.load_state_dict(payload["model_state_dict"])
        return cls(model, payload, device=device, benefit_threshold=benefit_threshold, checkpoint_sha256=_sha256(path))

    @torch.inference_mode()
    def analyze_degradation(self, image: Any) -> dict[str, Any]:
        return _analyze_da_model(self.model, image, device=self.device,
                                 benefit_threshold=self.benefit_threshold,
                                 checkpoint_sha256=self.checkpoint_sha256)


class CRNInference:
    """CRN-only pre-inspection ranking adapter; it does not run the DA-CNN."""

    def __init__(self, model: CRN, checkpoint: Mapping[str, Any], *, device: str | torch.device,
                 checkpoint_sha256: str | None = None) -> None:
        self.device = torch.device(device)
        self.crn_model = model.to(self.device).eval()
        self.crn_checkpoint = dict(checkpoint)
        self.temperature = float(checkpoint.get("temperature") or 1.0)
        self.probability_calibrated = bool(
            checkpoint.get("temperature") is not None and
            checkpoint.get("calibration_status") == "temperature_scaled_on_separate_calibration_split")
        self.checkpoint_sha256 = checkpoint_sha256
        self.last_degradation: dict[str, Any] | None = None

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str | torch.device = "cpu",
                        allow_ineligible: bool = False, allow_uncalibrated: bool = False) -> "CRNInference":
        path = Path(path).resolve()
        payload = load_checkpoint(path, expected_kind="claim_reliability_network", map_location="cpu",
                                  require_research_eligible=not allow_ineligible)
        if payload.get("feature_schema") != FEATURE_SCHEMA or payload.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("CRN checkpoint feature schema does not match this application")
        if int(payload.get("config", {}).get("input_dim", -1)) != len(FEATURE_NAMES):
            raise ValueError("CRN checkpoint input dimension does not match its declared feature schema")
        calibrated = (payload.get("temperature") is not None and
                      payload.get("calibration_status") == "temperature_scaled_on_separate_calibration_split")
        if not calibrated and not allow_uncalibrated:
            raise ValueError("CRN checkpoint lacks held-out temperature calibration; enable experimental uncalibrated loading to test scores")
        model = CRN(payload["config"]); model.load_state_dict(payload["model_state_dict"])
        return cls(model, payload, device=device, checkpoint_sha256=_sha256(path))

    @torch.inference_mode()
    def rank_targeted_claims(self, *, trajectories: Sequence[Any], original_verdicts: Sequence[Any],
                             limit: int, detections: Sequence[Any], matcher: Any,
                             original_claims: Sequence[Any], all_views: Sequence[str],
                             detector_available: bool | None = None,
                             ocr_text: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        from src.tavci import rank_targeted_claims
        _, pool = rank_targeted_claims(trajectories, original_verdicts, 2**31 - 1,
                                       detections=detections, matcher=matcher,
                                       original_claims=original_claims, strategy="all_eligible")
        _, legacy_pool = rank_targeted_claims(trajectories, original_verdicts, 2**31 - 1,
                                              detections=detections, matcher=matcher,
                                              original_claims=original_claims, strategy="tavci")
        legacy_by_key = {str(item.get("assertion_key", "")): item for item in legacy_pool}
        attach_preinspection_crn_features(
            pool=pool, trajectories=trajectories, original_verdicts=original_verdicts,
            detections=detections, matcher=matcher, original_claims=original_claims,
            all_views=all_views, detector_available=detector_available,
            ocr_text=ocr_text, degradation=None)
        ordered = []
        for item in pool:
            claim = item["claim"]
            key = str(item.get("assertion_key", ""))
            vector = torch.from_numpy(features_to_array(item["preinspection_crn_features"])).unsqueeze(0).to(self.device)
            logit = float(self.crn_model(vector)[0].cpu())
            score = 1.0 / (1.0 + float(np.exp(-max(-40.0, min(40.0, logit / self.temperature)))))
            legacy = legacy_by_key.get(key, {})
            item.update(selector_strategy="deep_learning_crn", legacy_tavci_priority=float(legacy.get("heuristic_priority", 0.0)),
                        legacy_tavci_priority_components=dict(legacy.get("priority_components", {})),
                        heuristic_priority=score, crn_error_probability=score, crn_logit=logit,
                        crn_temperature=self.temperature, crn_probability_calibrated=self.probability_calibrated,
                        crn_feature_schema=FEATURE_SCHEMA, deep_learning_features=item["preinspection_crn_features"],
                        priority_components={"crn_score": score})
            ordered.append(item)
        ordered.sort(key=lambda row: (-float(row["crn_error_probability"]), row["claim"].record_id))
        for rank, item in enumerate(ordered, 1):
            item["rank"] = rank
        return ordered[:max(0, int(limit))], ordered

    def provenance(self) -> dict[str, Any]:
        return {"mode": "crn_only", "da_checkpoint_sha256": None,
                "crn_checkpoint_sha256": self.checkpoint_sha256, "crn_feature_schema": FEATURE_SCHEMA,
                "crn_temperature": self.temperature, "crn_probability_calibrated": self.probability_calibrated,
                "ranker_role": "prioritization_only; existing original-image verification remains authoritative"}


@torch.inference_mode()
def collect_standard_tavci_features(*, trajectories: Sequence[Any], original_verdicts: Sequence[Any],
                                    eligible_target_pool: Sequence[dict[str, Any]], detections: Sequence[Any],
                                    matcher: Any, original_claims: Sequence[Any], all_views: Sequence[str],
                                    detector_available: bool | None = None, ocr_text: str | None = None,
                                    degradation: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Checkpoint-independent CRN feature collection from Standard TAVCI state."""
    attach_preinspection_crn_features(
        pool=eligible_target_pool, trajectories=trajectories, original_verdicts=original_verdicts,
        detections=detections, matcher=matcher, original_claims=original_claims, all_views=all_views,
        detector_available=detector_available, ocr_text=ocr_text, degradation=degradation)
    return [{"assertion_key": item["assertion_key"], "claim_id": item["claim"].record_id,
             "claim_text": item["claim"].text, "feature_schema": FEATURE_SCHEMA,
             "features": item["preinspection_crn_features"],
             "legacy_tavci_priority": item["legacy_tavci_priority"],
             "legacy_tavci_priority_components": item["legacy_tavci_priority_components"]}
            for item in eligible_target_pool]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class DeepLearningTAVCI:
    """Owns frozen inference models and ranks claims before targeted inspection.

    The CRN chooses what to inspect. It never supplies verification evidence or
    admits/removes a claim. TAVCI's existing original-image verifier remains the
    only admission gate.
    """

    def __init__(self, da_model: DACNN, crn_model: CRN, *, da_checkpoint: Mapping[str, Any],
                 crn_checkpoint: Mapping[str, Any], device: str | torch.device = "cpu",
                 benefit_threshold: float = 0.0) -> None:
        self.device = torch.device(device)
        self.da_model = da_model.to(self.device).eval()
        self.crn_model = crn_model.to(self.device).eval()
        self.da_checkpoint = dict(da_checkpoint)
        self.crn_checkpoint = dict(crn_checkpoint)
        self.temperature = float(crn_checkpoint.get("temperature") or 1.0)
        self.probability_calibrated = bool(
            crn_checkpoint.get("temperature") is not None and
            crn_checkpoint.get("calibration_status") == "temperature_scaled_on_separate_calibration_split")
        self.benefit_threshold = float(benefit_threshold)
        self.last_degradation: dict[str, Any] | None = None
        self.checkpoint_hashes: dict[str, str] = {}

    @classmethod
    def from_checkpoints(cls, da_path: str | Path, crn_path: str | Path, *,
                         device: str | torch.device = "cpu", benefit_threshold: float = 0.0,
                         allow_ineligible: bool = False, allow_uncalibrated: bool = False,
                         allow_unmeasured_benefits: bool = False) -> "DeepLearningTAVCI":
        da_path, crn_path = Path(da_path).resolve(), Path(crn_path).resolve()
        da_ckpt = load_checkpoint(da_path, expected_kind="da_cnn", map_location="cpu",
                                  require_research_eligible=not allow_ineligible)
        crn_ckpt = load_checkpoint(crn_path, expected_kind="claim_reliability_network", map_location="cpu",
                                   require_research_eligible=not allow_ineligible)
        if da_ckpt.get("benefit_label_count_train", 0) <= 0 and not allow_unmeasured_benefits:
            raise ValueError("DA-CNN checkpoint has no measured enhancement-benefit labels")
        if crn_ckpt.get("feature_schema") != FEATURE_SCHEMA or crn_ckpt.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("CRN checkpoint feature schema does not match this application")
        if int(crn_ckpt.get("config", {}).get("input_dim", -1)) != len(FEATURE_NAMES):
            raise ValueError("CRN checkpoint input dimension does not match its declared feature schema")
        da_config = da_ckpt.get("config", {})
        if (int(da_config.get("degradation_classes", -1)) != len(DEGRADATION_CLASSES) or
                int(da_config.get("enhancement_outputs", -1)) != len(ENHANCEMENTS)):
            raise ValueError("DA-CNN checkpoint output dimensions do not match this application")
        calibrated = (crn_ckpt.get("temperature") is not None and
                      crn_ckpt.get("calibration_status") == "temperature_scaled_on_separate_calibration_split")
        if not calibrated and not allow_uncalibrated:
            raise ValueError("CRN checkpoint lacks held-out temperature calibration; enable experimental uncalibrated loading to test scores")
        da = DACNN(da_ckpt["config"]); da.load_state_dict(da_ckpt["model_state_dict"])
        crn = CRN(crn_ckpt["config"]); crn.load_state_dict(crn_ckpt["model_state_dict"])
        controller = cls(da, crn, da_checkpoint=da_ckpt, crn_checkpoint=crn_ckpt,
                         device=device, benefit_threshold=benefit_threshold)
        controller.checkpoint_hashes = {"da_cnn_sha256": _sha256(da_path), "crn_sha256": _sha256(crn_path)}
        return controller

    @torch.inference_mode()
    def analyze_degradation(self, image: Any) -> dict[str, Any]:
        result = _analyze_da_model(self.da_model, image, device=self.device,
                                   benefit_threshold=self.benefit_threshold,
                                   checkpoint_sha256=self.checkpoint_hashes.get("da_cnn_sha256"))
        self.last_degradation = result
        return result

    @torch.inference_mode()
    def rank_targeted_claims(self, *, trajectories: Sequence[Any], original_verdicts: Sequence[Any],
                             limit: int, detections: Sequence[Any], matcher: Any,
                             original_claims: Sequence[Any], all_views: Sequence[str],
                             detector_available: bool | None = None,
                             ocr_text: str | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        # This asks the existing TAVCI pool builder for the complete eligible pool;
        # it does not inspect targeted claims or receive targeted verifier outputs.
        from src.tavci import rank_targeted_claims
        _, pool = rank_targeted_claims(trajectories, original_verdicts, 2**31 - 1,
                                       detections=detections, matcher=matcher,
                                       original_claims=original_claims, strategy="all_eligible")
        _, legacy_pool = rank_targeted_claims(trajectories, original_verdicts, 2**31 - 1,
                                              detections=detections, matcher=matcher,
                                              original_claims=original_claims, strategy="tavci")
        legacy_by_key = {str(item.get("assertion_key", "")): item for item in legacy_pool}
        attach_preinspection_crn_features(
            pool=pool, trajectories=trajectories, original_verdicts=original_verdicts,
            detections=detections, matcher=matcher, original_claims=original_claims,
            all_views=all_views, detector_available=detector_available,
            ocr_text=ocr_text, degradation=self.last_degradation)
        scores = []
        for item in pool:
            claim = item["claim"]
            legacy = legacy_by_key.get(str(item.get("assertion_key", "")), {})
            features = item["preinspection_crn_features"]
            vector = torch.from_numpy(features_to_array(features)).unsqueeze(0).to(self.device)
            logit = float(self.crn_model(vector)[0].cpu())
            probability = 1.0 / (1.0 + float(np.exp(-max(-40.0, min(40.0, logit / self.temperature)))))
            item["selector_strategy"] = "deep_learning_crn"
            item["legacy_tavci_priority"] = float(legacy.get("heuristic_priority", 0.0))
            item["legacy_tavci_priority_components"] = dict(legacy.get("priority_components", {}))
            item["heuristic_priority"] = probability
            item["crn_error_probability"] = probability
            item["crn_logit"] = logit
            item["crn_temperature"] = self.temperature
            item["crn_probability_calibrated"] = self.probability_calibrated
            item["crn_feature_schema"] = FEATURE_SCHEMA
            item["deep_learning_features"] = features
            item["priority_components"] = {"calibrated_crn_probability": probability}
            scores.append(item)
        ordered = sorted(scores, key=lambda row: (-float(row["crn_error_probability"]), row["claim"].record_id))
        for rank, item in enumerate(ordered, 1):
            item["rank"] = rank
        return ordered[:max(0, int(limit))], ordered

    def provenance(self) -> dict[str, Any]:
        return {"mode": "deep_learning_tavci", "da_checkpoint_sha256": self.checkpoint_hashes.get("da_cnn_sha256"),
                "crn_checkpoint_sha256": self.checkpoint_hashes.get("crn_sha256"),
                "crn_feature_schema": FEATURE_SCHEMA, "crn_temperature": self.temperature,
                "crn_probability_calibrated": self.probability_calibrated,
                "ranker_role": "prioritization_only; existing original-image verification remains authoritative"}

