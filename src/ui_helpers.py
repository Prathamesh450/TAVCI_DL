"""UI-independent helpers for the Visual Understanding page (kept out of Streamlit so they are unit-testable)."""
from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
from PIL import Image, ImageDraw

from .stubs import ScriptedGrounder, ScriptedVLM, describe_pixels
from .toolbox import Toolbox
from .understanding_pipeline import UnderstandingResult
from .usage import UsageTracker
from .vision_types import BBox, ClaimVerdict, SUPPORTED, PARTIAL, UNCERTAIN, UNSUPPORTED

STATUS_COLOURS = {SUPPORTED: (46, 160, 67), PARTIAL: (219, 171, 9), UNCERTAIN: (130, 130, 130), UNSUPPORTED: (207, 34, 46)}


def demo_toolbox(usage: Optional[UsageTracker] = None) -> Toolbox:
    """Scripted test doubles so the interface can be explored with no model. Everything derived from it is SIMULATED."""
    gen = ScriptedVLM("scripted-generator", "scripted-a",
                      rules=[(r"Describe", lambda ims, p: describe_pixels(ims[0]) + ".")])
    ver = ScriptedVLM("scripted-verifier", "scripted-b", default="unclear")
    return Toolbox(generator=gen, verifier=ver, grounder=ScriptedGrounder([]), usage=usage or UsageTracker())


def draw_boxes(image: Image.Image, items: Sequence[Tuple[BBox, str, Tuple[int, int, int]]], width: int = 3) -> Image.Image:
    """Draw ONLY boxes that came from a detector/probe (callers pass real boxes; nothing is synthesised here)."""
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    for box, label, col in items:
        d.rectangle([box.x0, box.y0, box.x1, box.y1], outline=col, width=width)
        if label:
            d.text((box.x0 + 3, max(0, box.y0 - 12)), label[:28], fill=col)
    return out


def claim_boxes(verdicts: Sequence[ClaimVerdict]) -> List[Tuple[BBox, str, Tuple[int, int, int]]]:
    out = []
    for v in verdicts:
        for r in v.regions()[:2]:
            out.append((r, f"{v.claim.value or v.claim.subject} [{v.status}]", STATUS_COLOURS[v.status]))
    return out


def claims_dataframe(verdicts: Sequence[ClaimVerdict]) -> pd.DataFrame:
    return pd.DataFrame([{"id": v.claim.id, "kind": v.claim.kind, "claim": v.claim.text, "importance": v.claim.importance, "status": v.status,
                          "independent evidence present": v.verified, "support (uncal.)": round(v.support, 2), "contradiction (uncal.)": round(v.contradiction, 2),
                          "independent families": ", ".join(sorted({e.family for e in v.evidence if e.independent and e.direction != 0})),
                          "broadened to": v.broadened_to or "", "from": v.claim.candidate} for v in verdicts])


def evidence_dataframe(v: ClaimVerdict) -> pd.DataFrame:
    return pd.DataFrame([{"family": e.family, "kind": e.kind, "direction": {1: "+", -1: "-", 0: "0"}[e.direction], "strength (prior)": e.strength,
                          "counted": e.independent, "detail": e.detail, "model": e.model_id,
                          "region": ",".join(str(int(x)) for x in e.region.to_list()) if e.region else "", "SIMULATED": e.simulated}
                         for e in v.evidence])


def models_dataframe(models: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for role, model in models.items():
        backend = model.get("backend_process") or {}
        profile = backend.get("launch_profile") or {}
        rows.append({"role": role, "model": model.get("model_id", model.get("name", "?")), "family": model.get("family", ""),
                          "load status": model.get("load_status", "not applicable"),
                          "quantization": model.get("quantization", "none"),
                          "load RAM estimate (GB)": (model.get("load_info") or {}).get("estimated_load_peak_ram_gb"),
                          "measured process RAM after load (GB)": (model.get("load_info") or {}).get("process_rss_after_load_gb"),
                          "backend PID": backend.get("pid"), "backend running at export": backend.get("running"),
                          "backend owned by session": backend.get("owned_by_this_process"),
                          "server alias": profile.get("alias"), "backend executable": backend.get("executable_path"),
                          "measured backend RSS (GB)": backend.get("rss_gib"),
                          "backend GPU memory (MiB)": backend.get("gpu_memory_mib"),
                          "remote (image leaves this machine)": bool(model.get("remote", False)),
                          "SIMULATED": bool(model.get("simulated", False))})
    return pd.DataFrame(rows)


def claims_csv(result: UnderstandingResult) -> str:
    """Export every claim occurrence in the experiment, not just the selected view."""
    fields = ["candidate", "transformation", "view_id", "claim_id", "canonical_claim_id", "claim_text",
              "subject", "predicate_property", "object", "claim_type", "polarity", "verification_status",
              "support_strength", "contradiction_strength", "evidence_sources", "evidence_independence",
              "inspected_on_original", "transformation_provenance", "record_id", "source_caption",
              "source_model", "source_type", "source_image_hash", "crop_coordinates",
              "source_caption_id", "source_quote", "source_span_start", "source_span_end",
              "entity_type", "quantifier", "ambiguity_status",
              "analysis_run_id", "analysis_input_signature", "source_fingerprint_sha256",
              "verification_strategy", "extractor_id", "extraction_execution_status",
              "reconstruction_enabled", "reconstruction_execution_status", "generator_model_id",
              "verifier_model_id", "reconstruction_decision", "reconstruction_category",
              "reconstruction_reason", "reconstruction_evidence_level", "reconstruction_policy_id",
              "reconstruction_independence", "target_inspection_records"]
    rows: List[Dict[str, Any]] = []
    reconstruction = result.caption_reconstruction or {}
    reconstruction_decisions: Dict[str, Dict[str, Any]] = {}
    for category, decisions in (reconstruction.get("content_plan") or {}).items():
        if isinstance(decisions, list):
            for decision in decisions:
                key = str(decision.get("assertion_key", ""))
                if key:
                    reconstruction_decisions[key] = {**decision, "_category": category}

    execution = result.execution_provenance or {}
    generator_identity = execution.get("generator_identity") or {}
    verifier_identity = execution.get("verifier_identity") or {}
    fingerprint = execution.get("source_fingerprint") or {}
    tavci_rows = (result.tavci or {}).get("targeted_inspections", [])

    def provenance_fields(record_id: Any, assertion_key: Any) -> Dict[str, Any]:
        matches = []
        for target in tavci_rows:
            if not isinstance(target, Mapping):
                continue
            target_id = target.get("claim_id") or target.get("record_id")
            if (record_id and target_id == record_id) or (
                    not record_id and assertion_key and target.get("assertion_key") == assertion_key):
                operation = target.get("inspection_operation") or target.get("operation") or {}
                result_row = target.get("final_inspection_result") or target.get("verdict") or {}
                verification_result = operation.get("verification_result") or {}
                matches.append({
                    "claim_id": target_id,
                    "assertion_key": target.get("assertion_key"),
                    "condition_id": target.get("condition_id", operation.get("condition_id")),
                    "status": target.get("inspection_status", operation.get("status")),
                    "machine_verdict": target.get("machine_verdict", operation.get("machine_verdict")),
                    "operation_id": operation.get("operation_id"),
                    "evidence_id": operation.get("evidence_provenance_id"),
                    "model_id": operation.get("model_id"),
                    "independent": operation.get("independent"),
                    "evidence_view": operation.get("evidence_view"),
                    "image_sha256": operation.get("image_sha256"),
                    "original_image_identity_sha256": operation.get("original_image_identity_sha256"),
                    "original_image_context_id": operation.get("original_image_context_id"),
                    "run_uuid": operation.get("run_uuid", target.get("run_uuid")),
                    "visible_evidence": verification_result.get("visible_evidence"),
                    "execution_status": operation.get("execution_status", operation.get("status")),
                    "error": operation.get("error"),
                    "evidence": result_row.get("evidence", []),
                })
        return {
            "analysis_run_id": execution.get("analysis_run_id", (result.tavci or {}).get("analysis_run_id", "")),
            "analysis_input_signature": execution.get("analysis_input_signature", ""),
            "source_fingerprint_sha256": fingerprint.get("fingerprint", ""),
            "verification_strategy": execution.get("verification_strategy", ""),
            "extractor_id": execution.get("extractor_id", ""),
            "extraction_execution_status": (reconstruction.get("execution_provenance") or {}).get(
                "extraction_execution_status", (result.tavci or {}).get("development_extraction", {}).get(
                    "execution_status", "")),
            "reconstruction_enabled": execution.get("reconstruction_enabled", False),
            "reconstruction_execution_status": execution.get("reconstruction_execution_status", ""),
            "generator_model_id": generator_identity.get("model_id", ""),
            "verifier_model_id": verifier_identity.get("model_id", ""),
            "target_inspection_records": json.dumps(matches, ensure_ascii=False, sort_keys=True,
                                                      separators=(",", ":")),
        }

    def reconstruction_fields(assertion_key: Any) -> Dict[str, Any]:
        decision = reconstruction_decisions.get(str(assertion_key or ""), {})
        return {"reconstruction_decision": decision.get("decision", ""),
                "reconstruction_category": decision.get("_category", ""),
                "reconstruction_reason": decision.get("reason", ""),
                "reconstruction_evidence_level": decision.get("evidence_level", ""),
                "reconstruction_policy_id": reconstruction.get("policy_id", ""),
                "reconstruction_independence": decision.get("independence", "")}
    for row in (result.tavci or {}).get("claims", []):
        verification = row.get("verification") or {}
        claim_data = verification.get("claim") or {}
        evidence = verification.get("evidence") or []
        rows.append({
            "candidate": row.get("view", row.get("candidate", "")),
            "transformation": row.get("transformation_id") or row.get("view", "original"),
            "view_id": row.get("view_id", row.get("view", "")),
            "claim_id": row.get("claim_id", ""),
            "canonical_claim_id": row.get("semantic_group_id") or row.get("assertion_key", ""),
            "claim_text": row.get("claim", ""), "subject": row.get("subject", ""),
            "predicate_property": row.get("property", ""), "object": row.get("object", ""),
            "claim_type": row.get("kind", ""), "polarity": row.get("polarity", ""),
            "verification_status": row.get("individual_verdict", "not_inspected"),
            "support_strength": verification.get("support", ""),
            "contradiction_strength": verification.get("contradiction", ""),
            "evidence_sources": json.dumps(sorted({str(e.get("family", "")) for e in evidence if e.get("family")})),
            "evidence_independence": json.dumps({"independent": [e.get("family", "") for e in evidence if e.get("independent")],
                                                  "dependent": [e.get("family", "") for e in evidence if not e.get("independent")]}),
            "inspected_on_original": bool(row.get("targeted_inspection")) or row.get("view") == "original",
            "transformation_provenance": json.dumps(row.get("transformation_provenance") or {}, sort_keys=True),
            "record_id": row.get("record_id", ""),
            "source_caption": row.get("source_caption", ""),
            "source_model": row.get("source_model", ""),
            "source_type": row.get("source_type", "global_candidate_caption"),
            "source_image_hash": row.get("source_image_hash", ""),
            "crop_coordinates": json.dumps(row.get("crop_coordinates")),
            "source_caption_id": claim_data.get("source_caption_id", ""),
            "source_quote": claim_data.get("source_quote", ""),
            "source_span_start": claim_data.get("source_span_start", ""),
            "source_span_end": claim_data.get("source_span_end", ""),
            "entity_type": claim_data.get("entity_type", ""),
            "quantifier": claim_data.get("quantifier", ""),
            "ambiguity_status": claim_data.get("ambiguity_status", ""),
            **reconstruction_fields(row.get("assertion_key")),
            **provenance_fields(claim_data.get("record_id") or row.get("claim_id"),
                                row.get("assertion_key")),
        })
    # Include all candidate claims, even when verification was disabled or a
    # candidate is outside the TAVCI trajectory set.
    reported_ids = {row.get("record_id") for row in rows}
    for view, outcome in result.candidates.items():
        verdict_by_key = {v.claim.assertion_key: v for v in outcome.verdicts}
        for claim in outcome.claims:
            if claim.record_id in reported_ids:
                continue
            verdict = verdict_by_key.get(claim.assertion_key)
            evidence = verdict.evidence if verdict else []
            rows.append({"candidate": view, "transformation": claim.transformation_id or view,
                         "view_id": view, "claim_id": claim.id,
                         "canonical_claim_id": claim.assertion_key, "claim_text": claim.text,
                         "subject": claim.subject, "predicate_property": claim.property_name or claim.value,
                         "object": claim.object, "claim_type": claim.kind, "polarity": claim.polarity,
                         "verification_status": verdict.status if verdict else "not_inspected",
                         "support_strength": verdict.support if verdict else "",
                         "contradiction_strength": verdict.contradiction if verdict else "",
                         "evidence_sources": json.dumps(sorted({e.family for e in evidence})),
                         "evidence_independence": json.dumps({"independent": [e.family for e in evidence if e.independent],
                                                               "dependent": [e.family for e in evidence if not e.independent]}),
                         "inspected_on_original": view == "original",
                         "transformation_provenance": json.dumps(claim.transformation_provenance or {}, sort_keys=True),
                         "record_id": claim.record_id, "source_caption": claim.source_caption,
                         "source_model": claim.source_model, "source_type": claim.source_type,
                         "source_image_hash": claim.source_image_hash,
                         "crop_coordinates": json.dumps(claim.crop_coordinates),
                         "source_caption_id": claim.source_caption_id,
                         "source_quote": claim.source_quote,
                         "source_span_start": claim.source_span_start if claim.source_span_start is not None else "",
                         "source_span_end": claim.source_span_end if claim.source_span_end is not None else "",
                         "entity_type": claim.entity_type, "quantifier": claim.quantifier,
                         "ambiguity_status": claim.ambiguity_status,
                          **reconstruction_fields(claim.assertion_key),
                          **provenance_fields(claim.record_id, claim.assertion_key)})
            reported_ids.add(claim.record_id)
    for observation in result.supplemental_region_observations:
        for item in observation.get("claims", []):
            claim = item.get("claim", {})
            verification = item.get("verification") or {}
            claim_data = claim
            evidence = (verification.get("evidence") or [])
            record_id = claim_data.get("record_id", "")
            if record_id in reported_ids:
                continue
            rows.append({
                "candidate": observation.get("candidate", "original"),
                "transformation": "original",
                "view_id": observation.get("view_id", ""),
                "claim_id": claim_data.get("id", ""),
                "canonical_claim_id": claim_data.get("assertion_key", ""),
                "claim_text": claim_data.get("text", ""),
                "subject": claim_data.get("subject", ""),
                "predicate_property": claim_data.get("property_name") or claim_data.get("value", ""),
                "object": claim_data.get("object", ""), "claim_type": claim_data.get("kind", ""),
                "polarity": claim_data.get("polarity", ""),
                "verification_status": item.get("verification_status", "not_inspected"),
                "support_strength": verification.get("support", ""),
                "contradiction_strength": verification.get("contradiction", ""),
                "evidence_sources": json.dumps(sorted({str(e.get("family", "")) for e in evidence if e.get("family")})),
                "evidence_independence": json.dumps({
                    "independent": [e.get("family", "") for e in evidence if e.get("independent")],
                    "dependent": [e.get("family", "") for e in evidence if not e.get("independent")]}),
                "inspected_on_original": True,
                "transformation_provenance": json.dumps(claim_data.get("transformation_provenance") or {}, sort_keys=True),
                "record_id": record_id, "source_caption": claim_data.get("source_caption", ""),
                "source_model": claim_data.get("source_model", observation.get("source_model", "")),
                "source_type": claim_data.get("source_type", "supplemental_region_caption"),
                "source_image_hash": claim_data.get("source_image_hash", observation.get("source_image_hash", "")),
                "crop_coordinates": json.dumps(claim_data.get("crop_coordinates", observation.get("crop_coordinates"))),
                "source_caption_id": claim_data.get("source_caption_id", ""),
                "source_quote": claim_data.get("source_quote", ""),
                "source_span_start": claim_data.get("source_span_start", ""),
                "source_span_end": claim_data.get("source_span_end", ""),
                "entity_type": claim_data.get("entity_type", ""),
                "quantifier": claim_data.get("quantifier", ""),
                "ambiguity_status": claim_data.get("ambiguity_status", ""),
                **reconstruction_fields(claim_data.get("assertion_key")),
                 **provenance_fields(record_id, claim_data.get("assertion_key")),
            })
            reported_ids.add(record_id)
    # Occurrence record IDs are unique; keep the first if an upstream ledger repeats a row.
    unique = {row.get("record_id") or f"{row.get('view_id')}:{row.get('claim_id')}:{row.get('canonical_claim_id')}": row for row in rows}
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(unique.values())
    return buf.getvalue()


def validate_claims_csv(result: UnderstandingResult, csv_text: Optional[str] = None) -> Dict[str, Any]:
    """Check CSV occurrence IDs against the JSON TAVCI claim ledger."""
    text = csv_text if csv_text is not None else claims_csv(result)
    exported = list(csv.DictReader(io.StringIO(text)))
    expected = {str(row.get("record_id", "")) for row in (result.tavci or {}).get("claims", []) if row.get("record_id")}
    expected.update(claim.record_id for outcome in result.candidates.values() for claim in outcome.claims)
    expected.update(item.get("claim", {}).get("record_id", "")
                    for observation in result.supplemental_region_observations
                    for item in observation.get("claims", []) if item.get("claim", {}).get("record_id"))
    actual = {row.get("record_id", "") for row in exported if row.get("record_id")}
    return {"valid": expected <= actual and len(exported) == len(actual),
            "expected_occurrences": len(expected), "exported_occurrences": len(actual),
            "missing_record_ids": sorted(expected - actual), "duplicate_record_ids": len(exported) - len(actual)}


def result_json(result: UnderstandingResult) -> str:
    return json.dumps(result.to_dict(), indent=1, default=str)


def sample_image_bytes() -> bytes:
    """A small synthetic image (shapes on a gradient), deterministic; for trying the interface without uploading anything."""
    import numpy as np
    w, h = 480, 320
    g = np.linspace(60, 190, w, dtype=np.uint8)[None, :].repeat(h, 0)
    arr = np.stack([g, np.full_like(g, 120), g[:, ::-1]], axis=-1)
    im = Image.fromarray(arr)
    d = ImageDraw.Draw(im)
    d.rectangle([60, 150, 200, 260], fill=(200, 40, 40))
    d.ellipse([280, 90, 400, 210], fill=(240, 220, 60))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()
