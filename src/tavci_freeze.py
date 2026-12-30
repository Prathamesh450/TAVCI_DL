"""Deterministic TAVCI dataset/run freeze validation and construction."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import uuid
import sys
from pathlib import Path
from typing import Any, Mapping

from PIL import Image

from src.tavci_protocol import PROVENANCE_FIELDS, load_protocol_provenance
from src.vision_types import (INFERENCE_IMAGE_PREPROCESSING_POLICY,
    canonical_original_image_identity, prepare_inference_image_rgb)
from src.runtime_provenance import collect_software_snapshot, validate_runtime_provenance

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_CATEGORIES = ("people_interactions", "animals", "vehicles_transport", "everyday_objects_indoor",
                       "landscapes_outdoor", "documents_signs_visible_text")
MAX_PIXELS = 40_000_000
SOURCE_FILES = ("src", "scripts")
CONFIG_FILES = ("configs/tavci_ablation.example.json", "configs/tavci_ablation.cuda_required.v1.json")
REQUIRED_DEPENDENCY_INPUTS = (
    "requirements.txt", "requirements/lock-tested-sandbox.txt", "config.py",
    "src/model_registry.py", "src/llama_cpp_backend.py",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def freeze_digest(freeze: Mapping[str, Any]) -> str:
    payload = dict(freeze)
    payload.pop("freeze_id", None)
    payload.pop("freeze_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_no}: expected JSON object")
        rows.append(value)
    return rows


def _load_dataset(manifest_path: Path) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    issues: list[str] = []
    raw = _read_jsonl(manifest_path)
    image_root = (manifest_path.parent / "pilot_images").resolve()
    seen: set[str] = set()
    counts: dict[str, int] = {}
    validated = []
    for index, row in enumerate(raw, 1):
        image_id = str(row.get("image_id") or "")
        if not image_id or image_id in seen:
            issues.append(f"dataset row {index}: missing or duplicate image_id {image_id!r}")
            continue
        seen.add(image_id)
        if not (row.get("source_image_id") or row.get("source_id")):
            issues.append(f"{image_id}: source ID is missing")
        for field in ("original_url","landing_url","author","license","license_url","date_accessed_utc"):
            if not str(row.get(field) or "").strip(): issues.append(f"{image_id}: required source/rights metadata {field} is missing")
        if row.get("source_verified") is not True or row.get("rights_verified") is not True:
            issues.append(f"{image_id}: source/rights verification flags are not both true")
        category = str(row.get("category") or "")
        counts[category] = counts.get(category, 0) + 1
        image_path = (manifest_path.parent / str(row.get("path") or "")).resolve()
        try:
            image_path.relative_to(image_root)
        except ValueError:
            issues.append(f"{image_id}: path escapes pilot_images: {image_path}")
            continue
        if not image_path.is_file():
            issues.append(f"{image_id}: missing image file {image_path}")
            continue
        file_hash = sha256_file(image_path)
        expected_file = str(row.get("sha256") or "").lower()
        if not expected_file or file_hash != expected_file:
            issues.append(f"{image_id}: encoded-file SHA-256 missing or mismatched")
        try:
            with Image.open(image_path) as opened:
                fmt = opened.format
                image = prepare_inference_image_rgb(opened)
                image.load()
                identity = canonical_original_image_identity(image)
        except Exception as exc:
            issues.append(f"{image_id}: image decode/identity failed: {type(exc).__name__}: {exc}")
            continue
        ident = identity.to_dict()
        if ident["width"] * ident["height"] > MAX_PIXELS:
            issues.append(f"{image_id}: decoded image exceeds {MAX_PIXELS:,}-pixel safety limit")
        expected_pixel = str(row.get("rgb_pixel_sha256") or "").lower()
        if not expected_pixel or ident["pixel_sha256"] != expected_pixel:
            issues.append(f"{image_id}: canonical RGB pixel SHA-256 missing or mismatched")
        if row.get("width") and int(row["width"]) != ident["width"]:
            issues.append(f"{image_id}: recorded width does not match decoded image")
        if row.get("height") and int(row["height"]) != ident["height"]:
            issues.append(f"{image_id}: recorded height does not match decoded image")
        if fmt != row.get("format"):
            issues.append(f"{image_id}: recorded format does not match decoded format")
        validated.append({**row, "resolved_path": image_path, "file_sha256_actual": file_hash,
                          "canonical_identity": ident, "decoded_format": fmt})
    if len(raw) != 24:
        issues.append(f"pilot manifest has {len(raw)} records; expected 24")
    if set(counts) != set(EXPECTED_CATEGORIES) or any(counts.get(category) != 4 for category in EXPECTED_CATEGORIES):
        issues.append(f"category distribution must be four per required category; observed {counts}")
    return validated, issues, {"record_count": len(raw), "category_counts": counts,
                               "manifest_sha256": sha256_file(manifest_path),
                               "verified_image_count": len(validated)}


def _load_run(run_dir: Path, dataset_rows: list[dict[str, Any]], protocol: Mapping[str, Any]) -> tuple[dict[str, Any] | None, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    issues: list[str] = []
    paths = {name: run_dir / name for name in ("run_manifest.json", "records.jsonl", "predictions.jsonl")}
    for path in paths.values():
        if not path.is_file():
            issues.append(f"required run artifact missing: {path}")
    if issues:
        return None, [], [], issues
    try:
        manifest = json.loads(paths["run_manifest.json"].read_text(encoding="utf-8"))
        records = _read_jsonl(paths["records.jsonl"])
        predictions = _read_jsonl(paths["predictions.jsonl"])
    except Exception as exc:
        return None, [], [], [f"run artifact parse failed: {type(exc).__name__}: {exc}"]
    image_ids = {str(row["image_id"]) for row in dataset_rows}
    dataset_hashes = {str(row["image_id"]): str(row.get("file_sha256_actual") or "") for row in dataset_rows}
    manifest_images = manifest.get("images", [])
    manifest_ids_list = [str(row.get("image_id") or "") for row in manifest_images]
    manifest_ids = set(manifest_ids_list)
    if manifest_ids != image_ids:
        issues.append(f"run manifest image set differs from 24-image pilot (run={len(manifest_ids)}, pilot={len(image_ids)})")
    if len(manifest_images) != 24 or len(manifest_ids_list) != 24 or len(manifest_ids) != 24:
        issues.append("run manifest must contain exactly 24 unique image records")
    configured_image_policy = str((manifest.get("configuration") or {}).get("image_preprocessing") or "")
    expected_image_policy = f"{INFERENCE_IMAGE_PREPROCESSING_POLICY}; shared src.vision_types.prepare_inference_image_rgb"
    if configured_image_policy != expected_image_policy:
        issues.append("run manifest does not declare the canonical inference image identity preprocessing policy")
    for item in manifest_images:
        image_id = str(item.get("image_id") or "")
        if not image_id or not item.get("sha256") or item.get("sha256") != dataset_hashes.get(image_id):
            issues.append(f"run manifest image identity/hash missing or mismatched for {image_id!r}")
    run_hash = str(manifest.get("run_hash") or "")
    run_uuid = str(manifest.get("run_uuid") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", run_hash):
        issues.append("run manifest run_hash is missing or malformed")
    try:
        if str(uuid.UUID(run_uuid)) != run_uuid:
            raise ValueError("noncanonical UUID")
    except (ValueError, TypeError, AttributeError):
        issues.append("run manifest run_uuid is missing or malformed")
    actual_protocol = manifest.get("annotation_protocol_provenance") or {}
    for field in PROVENANCE_FIELDS:
        if str(actual_protocol.get(field) or "") != str(protocol.get(field) or ""):
            issues.append(f"run manifest protocol/template provenance missing or mismatched: {field}")
    expected_conditions = set((manifest.get("conditions") or {}).keys())
    if not {"A", "B", "C", "D", "E", "F", "G"}.issubset(expected_conditions) or expected_conditions - set("ABCDEFGH"):
        issues.append(f"run manifest has invalid condition set: {sorted(expected_conditions)}")
    expected_pairs = {(image_id, condition) for image_id in image_ids for condition in expected_conditions}
    grouped_records: dict[tuple[str, str], dict[str, Any]] = {}
    for row in records:
        key = (str(row.get("image_id")), str(row.get("condition")))
        if key not in expected_pairs:
            issues.append(f"unexpected or stale condition record: {key}")
        if key in grouped_records:
            issues.append(f"duplicate condition record: {key}")
        grouped_records[key] = row
        if row.get("run_hash") != run_hash or row.get("run_uuid") != run_uuid:
            issues.append(f"record run identity differs from run manifest: {key}")
        if str(row.get("image_sha256") or "") != dataset_hashes.get(key[0]):
            issues.append(f"record image hash differs from verified dataset: {key}")
        for field in PROVENANCE_FIELDS:
            if str(row.get(field) or "") != str(protocol.get(field) or ""):
                issues.append(f"record top-level {field} missing or mismatched: {key}")
            if str((row.get("target_selection") or {}).get(field) or "") != str(protocol.get(field) or ""):
                issues.append(f"record selection {field} missing or mismatched: {key}")
        if row.get("condition") in {"E", "F", "G"} and row.get("status") != "complete":
            issues.append(f"incomplete E/F/G record: {key} status={row.get('status')!r}")
    by_prediction: dict[tuple[str, str], dict[str, Any]] = {}
    for row in predictions:
        key = (str(row.get("image_id")), str(row.get("condition")))
        if key not in expected_pairs:
            issues.append(f"unexpected or stale prediction record: {key}")
        if key in by_prediction:
            issues.append(f"duplicate prediction record: {key}")
        by_prediction[key] = row
        if row.get("run_hash") != run_hash or row.get("run_uuid") != run_uuid:
            issues.append(f"prediction run identity differs from run manifest: {key}")
        if str(row.get("image_sha256") or "") != dataset_hashes.get(key[0]):
            issues.append(f"prediction image hash differs from verified dataset: {key}")
        for field in PROVENANCE_FIELDS:
            if str(row.get(field) or "") != str(protocol.get(field) or ""):
                issues.append(f"prediction top-level {field} missing or mismatched: {key}")
            if str((row.get("target_selection") or {}).get(field) or "") != str(protocol.get(field) or ""):
                issues.append(f"prediction selection {field} missing or mismatched: {key}")
    if set(grouped_records) != expected_pairs:
        issues.append(f"record image/condition combinations incomplete: expected {len(expected_pairs)}, observed {len(grouped_records)}")
    if set(by_prediction) != expected_pairs:
        issues.append(f"prediction image/condition combinations incomplete: expected {len(expected_pairs)}, observed {len(by_prediction)}")
    for image_id in sorted(image_ids):
        efg_records = [grouped_records.get((image_id, condition)) for condition in "EFG"]
        if any(row is None for row in efg_records):
            continue
        selections = [row.get("target_selection") or {} for row in efg_records]
        for field in ("eligible_pool_sha256", "eligible_claims_content_sha256", "caption_bank_sha256",
                      "original_evidence_context_sha256", "target_claim_limit_k", "maximum_targeted_call_budget"):
            values = [item.get(field) for item in selections]
            if not values[0] or len({json.dumps(v, sort_keys=True) for v in values}) != 1:
                issues.append(f"{image_id}: E/F/G {field} missing or unequal")
    return manifest, records, predictions, issues


def validate_freeze_inputs(manifest_path: str | Path, run_dir: str | Path,
                           protocol_path: str | Path | None = None,
                           template_path: str | Path | None = None,
                           guide_path: str | Path | None = None,
                           analysis_plan_path: str | Path | None = None) -> dict[str, Any]:
    dataset_manifest = Path(manifest_path).resolve()
    run_root = Path(run_dir).resolve()
    protocol = load_protocol_provenance(protocol_path, template_path, guide_path, analysis_plan_path)
    dataset, dataset_issues, dataset_summary = _load_dataset(dataset_manifest)
    run_manifest, records, predictions, run_issues = _load_run(run_root, dataset, protocol)
    issues = dataset_issues + run_issues
    record_index = {(str(row.get("image_id")), str(row.get("condition"))): row for row in records}
    prediction_index = {(str(row.get("image_id")), str(row.get("condition"))): row for row in predictions}
    run_image_hashes={str(item.get("image_id")):str(item.get("sha256") or "") for item in (run_manifest or {}).get("images",[])}
    for image in dataset:
        if str(image["image_id"]) in run_image_hashes and run_image_hashes[str(image["image_id"])] != str(image.get("file_sha256_actual")):
            issues.append(f"{image['image_id']}: run image file hash does not match the verified pilot image")
    for image in dataset:
        image_id = str(image["image_id"])
        triples = [record_index.get((image_id, condition)) for condition in "EFG"]
        if any(row is None for row in triples):
            continue
        selections = [row.get("target_selection") or {} for row in triples]
        pool_hashes = [item.get("eligible_pool_sha256") for item in selections]
        pools = [item.get("eligible_claims", []) for item in selections]
        pool_ids = [[str(claim.get("claim_id") or "") for claim in pool] for pool in pools]
        normalized_pools = [sorted((json.dumps(claim,sort_keys=True,ensure_ascii=False,separators=(",",":")) for claim in pool)) for pool in pools]
        ks = [item.get("target_claim_limit_k") for item in selections]
        duplicate_or_missing_ids = any(not ids or any(not claim_id for claim_id in ids) or len(ids)!=len(set(ids)) for ids in pool_ids)
        missing_claim_identity = any(not str(claim.get("assertion_key") or "").strip() or
            not str(claim.get("claim") or claim.get("text") or claim.get("assertion_text") or "").strip()
            for pool in pools for claim in pool)
        if duplicate_or_missing_ids or missing_claim_identity or not all(pool_hashes) or len(set(pool_hashes)) != 1 or any(pool != normalized_pools[0] for pool in normalized_pools[1:]):
            issues.append(f"{image_id}: E/F/G eligible-pool records differ, duplicate claim IDs, or incomplete claim identity/text")
        if pools and pools[0]:
            assertions=[str(claim.get("assertion_key") or "") for claim in pools[0]]
            actual_pool_hash=sha256_bytes(canonical_json_bytes(sorted(assertions)))
            canonical_claims=sorted(pools[0],key=lambda claim:(str(claim.get("claim_id") or ""),str(claim.get("assertion_key") or ""),str(claim.get("text") or claim.get("claim") or "")))
            content_hash=sha256_bytes(canonical_json_bytes(canonical_claims))
            if not assertions or actual_pool_hash!=pool_hashes[0]:
                issues.append(f"{image_id}: eligible-pool hash does not match frozen assertion keys")
            declared_content_hashes=[item.get("eligible_claims_content_sha256") for item in selections]
            if not all(declared_content_hashes) or len(set(declared_content_hashes))!=1 or content_hash!=declared_content_hashes[0]:
                issues.append(f"{image_id}: E/F/G exact eligible-claim content hashes are missing, differ, or mismatch")
        if len(set(ks)) != 1 or ks[0] in (None, 0):
            issues.append(f"{image_id}: E/F/G K mismatch or missing/zero K: {ks}")
        caption_hashes = [item.get("caption_bank_sha256") for item in selections]
        context_hashes = [item.get("original_evidence_context_sha256") for item in selections]
        contexts = [item.get("original_evidence_context") for item in selections]
        raw_caption_banks=[record.get("raw_captions") or {} for record in triples]
        recomputed_caption_hashes=[sha256_bytes(canonical_json_bytes(captions)) for captions in raw_caption_banks]
        if not all(caption_hashes) or len(set(caption_hashes)) != 1 or len(set(recomputed_caption_hashes))!=1 or recomputed_caption_hashes[0]!=caption_hashes[0]:
            issues.append(f"{image_id}: E/F/G caption-bank hashes are missing, differ, or do not match raw caption artifacts")
        if not all(context_hashes) or len(set(context_hashes)) != 1:
            issues.append(f"{image_id}: E/F/G original-evidence context hashes are missing or differ")
        if any(not isinstance(context, Mapping) for context in contexts) or len({json.dumps(context,sort_keys=True,ensure_ascii=False,separators=(",",":")) for context in contexts})!=1:
            issues.append(f"{image_id}: E/F/G original-evidence context records are missing or differ")
        else:
            context_for_hash=dict(contexts[0]); declared_context_hash=context_for_hash.pop("sha256",None)
            independence_note=context_for_hash.pop("independence_note",None)
            recomputed_context_hash=sha256_bytes(json.dumps(context_for_hash,ensure_ascii=False,sort_keys=True,separators=(",", ":")).encode("utf-8"))
            if declared_context_hash!=context_hashes[0] or recomputed_context_hash!=context_hashes[0] or not independence_note:
                issues.append(f"{image_id}: original-evidence context content hash or provenance note is invalid")
        if any(item.get("efg_paired_pool_valid") is not True for item in selections):
            issues.append(f"{image_id}: runner does not attest a valid E/F/G paired pool")
        for condition, record in zip("EFG", triples):
            selection = record.get("target_selection") or {}
            selected = selection.get("selected_claims", [])
            selected_ids = [str(row.get("claim_id") or "") for row in selected]
            if len(selected_ids) != len(set(selected_ids)) or any(not claim_id for claim_id in selected_ids):
                issues.append(f"{image_id}/{condition}: selected claim IDs missing or duplicated")
            if len(selected_ids) != int(ks[0] or 0):
                issues.append(f"{image_id}/{condition}: selected target count {len(selected_ids)} does not equal K={ks[0]}")
            if not set(selected_ids).issubset(set(pool_ids[0] if pool_ids else [])):
                issues.append(f"{image_id}/{condition}: selected target outside frozen eligible pool")
            prediction = prediction_index.get((image_id, condition), {})
            prediction_selection=prediction.get("target_selection") or {}
            if prediction_selection != selection:
                issues.append(f"{image_id}/{condition}: record and prediction target-selection records differ")
            for field in ("eligible_pool_sha256","eligible_claims_content_sha256","caption_bank_sha256",
                          "original_evidence_context_sha256","target_claim_limit_k","maximum_targeted_call_budget"):
                if prediction_selection.get(field)!=selection.get(field):
                    issues.append(f"{image_id}/{condition}: record/prediction {field} mismatch")
            for field in PROVENANCE_FIELDS:
                if str(record.get(field) or "") != str(protocol.get(field) or ""):
                    issues.append(f"{image_id}/{condition}: record top-level {field} missing or mismatched")
                if str(selection.get(field) or "") != str(protocol.get(field) or ""):
                    issues.append(f"{image_id}/{condition}: selection {field} missing or mismatched")
                if str(prediction.get(field) or "") != str(protocol.get(field) or ""):
                    issues.append(f"{image_id}/{condition}: prediction {field} missing or mismatched")
    software_environment = {}
    if run_manifest:
        try:
            effective_config_sha256=sha256_bytes(canonical_json_bytes(run_manifest.get("configuration") or {}))
            software_environment=_environment(run_manifest,effective_config_sha256,run_root)
        except Exception as exc:
            issues.append(f"software/configuration provenance validation failed: {type(exc).__name__}: {exc}")
    return {"schema": "tavci-freeze-readiness-v1", "ready": not issues,
            "dataset": dataset_summary, "run_dir": str(run_root), "run_schema": (run_manifest or {}).get("schema"),
            "run_hash": (run_manifest or {}).get("run_hash"), "run_uuid": (run_manifest or {}).get("run_uuid"),
            "protocol_provenance": {field: protocol[field] for field in PROVENANCE_FIELDS},
            "software_environment": software_environment,
            "issues": issues, "validation_scope": "read-only; no inference or annotations generated"}


def _environment(run_manifest: Mapping[str, Any], config_hash: str, run_dir: Path | None = None) -> dict[str, Any]:
    source_paths = set()
    for base in SOURCE_FILES:
        folder = PROJECT_ROOT / base
        if not folder.is_dir():
            raise ValueError(f"required source directory is missing: {folder}")
        source_paths.update(path for path in folder.rglob("*.py")
                            if not any(part in {"__pycache__", ".pytest_cache", ".venv"} for part in path.parts))
    source_paths.update(path for path in PROJECT_ROOT.glob("*.py") if path.is_file())
    pages_dir = PROJECT_ROOT / "pages"
    if pages_dir.is_dir():
        source_paths.update(path for path in pages_dir.rglob("*.py") if path.is_file()
                            and not any(part in {"__pycache__", ".pytest_cache", ".venv"} for part in path.parts))
    required_root_source = (PROJECT_ROOT / "config.py", PROJECT_ROOT / "app.py")
    missing_root = [str(path) for path in required_root_source if not path.is_file()]
    if missing_root:
        raise ValueError("required root application sources are missing: " + ", ".join(missing_root))
    current_source = {path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path) for path in sorted(source_paths)}
    recorded_source = run_manifest.get("software_source_sha256_manifest") or {}
    if not recorded_source or recorded_source != current_source:
        raise ValueError("run-time Python source hashes are missing or differ from the current source inventory")
    source = dict(recorded_source)
    current_configs = {path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path)
               for path in sorted((PROJECT_ROOT / "configs").rglob("*.json")) if path.is_file()}
    recorded_configs = run_manifest.get("software_configuration_sha256_manifest") or {}
    config_source = (run_manifest.get("configuration") or {}).get("configuration_source") or {}
    config_path = Path(str(config_source.get("path") or "")).resolve()
    if not config_path.is_file() or not config_source.get("sha256") or sha256_file(config_path) != config_source.get("sha256"):
        raise ValueError("effective experiment configuration source is missing or its recorded hash does not match")
    try:
        config_rel = config_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError as exc:
        raise ValueError("effective experiment configuration must be stored inside the canonical project root") from exc
    expected_configs = dict(current_configs)
    expected_configs[config_rel] = sha256_file(config_path)
    if not recorded_configs or recorded_configs != expected_configs:
        raise ValueError("run-time configuration hashes are missing or differ from current configs/effective config")
    configs = dict(recorded_configs)
    required_dependencies = tuple(PROJECT_ROOT / rel for rel in REQUIRED_DEPENDENCY_INPUTS)
    missing_deps = [str(path) for path in required_dependencies if not path.is_file()]
    if missing_deps:
        raise ValueError("required dependency input files are missing: " + ", ".join(missing_deps))
    dependencies = {path.relative_to(PROJECT_ROOT).as_posix(): sha256_file(path) for path in required_dependencies}
    declared_dependencies = (run_manifest.get("software_dependency_inputs") or {})
    missing_declared = sorted(set(REQUIRED_DEPENDENCY_INPUTS) - {str(key).replace("\\", "/") for key in declared_dependencies})
    if missing_declared:
        raise ValueError("run manifest omits required dependency inputs: " + ", ".join(missing_declared))
    for rel, expected in declared_dependencies.items():
        path = (PROJECT_ROOT / str(rel)).resolve()
        try:
            path.relative_to(PROJECT_ROOT.resolve())
        except ValueError as exc:
            raise ValueError(f"run dependency input escapes canonical project root: {rel}") from exc
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"run dependency input is missing or changed: {rel}")
        dependencies[str(rel).replace("\\", "/")] = sha256_file(path)
    if not declared_dependencies or any(dependencies.get(rel) != expected for rel, expected in declared_dependencies.items()):
        raise ValueError("dependency hashes do not match the run-time dependency inventory")
    protocol_files = {}
    protocol_files_recorded = run_manifest.get("annotation_protocol_files") or {}
    for artifact, path_key, sha_field in (
        ("annotation_protocol", "protocol", "annotation_protocol_sha256"),
        ("annotation_template", "template", "annotation_template_sha256"),
        ("annotation_guide", "guide", "annotation_guide_sha256"),
        ("analysis_plan", "analysis_plan", "analysis_plan_sha256"),
    ):
        path = Path(str(protocol_files_recorded.get(path_key) or "")).resolve()
        declared = (run_manifest.get("annotation_protocol_provenance") or {}).get(sha_field)
        if not path.is_file() or not declared or sha256_file(path) != declared:
            raise ValueError(f"run {artifact} provenance file missing or hash mismatch")
        try:
            relative = path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError as exc:
            raise ValueError(f"{artifact} file must be inside canonical project root") from exc
        protocol_files[artifact] = {"path": relative, "sha256": declared}
    runtime_provenance = run_manifest.get("runtime_provenance")
    runtime_issues = validate_runtime_provenance(runtime_provenance or {}, current_software=collect_software_snapshot())
    if runtime_issues:
        raise ValueError("run runtime provenance is missing, unsafe, or stale: " + "; ".join(runtime_issues))
    runtime_provenance = dict(runtime_provenance)
    libraries = dict((runtime_provenance.get("software") or {}).get("packages") or {})
    model = run_manifest.get("model") or {}
    provenance = run_manifest.get("model_provenance") or {}
    def hash_inventory(value: Any, prefix: str = "") -> dict[str, str]:
        result = {}
        if isinstance(value, Mapping):
            for key, child in value.items():
                name = f"{prefix}.{key}" if prefix else str(key)
                if "sha256" in str(key).lower() and isinstance(child, str): result[name] = child
                elif isinstance(child, Mapping): result.update(hash_inventory(child, name))
        return result
    safe_files = {}
    for label, item in (provenance.get("files") or {}).items():
        if isinstance(item, Mapping):
            safe_files[str(label)] = {key:item.get(key) for key in ("filename","exists","sha256") if key in item}
    safe_model_provenance = {
        **{key:model.get(key) for key in ("model_id","model_revision","quantization") if key in model},
        **{key:provenance.get(key) for key in ("catalogue_key","original_model_id","original_revision",
            "gguf_repo","gguf_revision","quantization","alias") if key in provenance},
        "files":safe_files,
        "artifact_hashes":hash_inventory(provenance),
    }
    hardware = {}
    preflight = (run_dir / "preflight.json") if run_dir else None
    if preflight and preflight.is_file():
        try:
            pre=json.loads(preflight.read_text(encoding="utf-8")); snap=pre.get("resource_snapshot") or {}
            allowed=("gpu_available","gpu_model","gpu_name","gpu_vram_total_gib","gpu_vram_free_gib",
                     "host_ram_total_gib","host_ram_available_gib","cpu_count","cuda_available")
            hardware={key:snap[key] for key in allowed if key in snap}
        except Exception:
            hardware={"preflight_parse":"unavailable"}
    return {"source_sha256_manifest": source, "configuration_sha256_manifest": configs,
            "dependency_sha256_manifest": dependencies, "protocol_artifact_files": protocol_files,
            "effective_run_configuration_sha256": config_hash, "python_version": sys.version.split()[0],
            "platform_identity": (runtime_provenance.get("software") or {}).get("os"),
            "library_versions": libraries, "runtime_provenance": runtime_provenance,
            "model_identity": {key: model.get(key) for key in
                ("provider", "model_id", "family", "alias", "remote", "simulated") if key in model},
            "model_weight_hashes_when_available": safe_model_provenance,
            "hardware_when_available": hardware,
            "runner_version": (run_manifest.get("implementation_versions") or {})}


def build_freeze(manifest_path: str | Path, run_dir: str | Path, output_path: str | Path,
                 protocol_path: str | Path | None = None, template_path: str | Path | None = None,
                 guide_path: str | Path | None = None, analysis_plan_path: str | Path | None = None) -> dict[str, Any]:
    output = Path(output_path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen output: {output}")
    readiness = validate_freeze_inputs(manifest_path, run_dir, protocol_path, template_path, guide_path, analysis_plan_path)
    if not readiness["ready"]:
        raise ValueError("freeze is not complete; run the validator and resolve every issue before building")
    project = PROJECT_ROOT
    dataset_path = Path(manifest_path).resolve()
    run_root = Path(run_dir).resolve()
    protocol = readiness["protocol_provenance"]
    dataset, dataset_issues, dataset_summary = _load_dataset(dataset_path)
    run_manifest = json.loads((run_root / "run_manifest.json").read_text(encoding="utf-8"))
    records = _read_jsonl(run_root / "records.jsonl")
    record_index = {(str(row["image_id"]), str(row["condition"])): row for row in records}
    images = []
    for row in dataset:
        image_id = str(row["image_id"])
        e_record = record_index[(image_id, "E")]
        selections = {condition: record_index[(image_id, condition)]["target_selection"] for condition in "EFG"}
        caption_bank = []
        raw_captions = e_record.get("raw_captions") or {}
        for view, caption in sorted(raw_captions.items()):
            caption_bank.append({"caption_id": f"{image_id}:{view}", "caption": caption,
                "caption_condition": "global_caption", "transformation_condition": view,
                "model_identifier": run_manifest.get("model", {}).get("model_id"),
                "model_revision": (run_manifest.get("model_provenance") or {}).get("model_revision"),
                "generation_configuration": (e_record.get("condition_config") or {}),
                "prompt_sha256": run_manifest.get("prompt_sha256"),
                "output_artifact_sha256": sha256_bytes(str(caption).encode("utf-8")),
                "run_id": run_manifest.get("run_uuid")})
        claims = [dict(claim) for claim in selections["E"].get("eligible_claims", [])]
        strategies = {}
        for condition in "EFG":
            selection = selections[condition]
            condition_cfg=record_index[(image_id,condition)].get("condition_config") or {}
            ranking_configuration={"strategy":selection.get("strategy"),
                "selector_algorithm_id":(run_manifest.get("selector") or {}).get("algorithm_id"),
                "selector_algorithm_version":(run_manifest.get("selector") or {}).get("algorithm_version"),
                "selector_weights":condition_cfg.get("tavci_selector_weights",(run_manifest.get("selector") or {}).get("weights",{})),
                "uncertainty_only_weights":(run_manifest.get("selector") or {}).get("uncertainty_only_weights",{}),
                "feature_configuration":selection.get("feature_configuration",{}),
                "condition_configuration":condition_cfg}
            strategies[condition] = {"strategy_id": condition, "strategy_version": selection.get("algorithm_version"),
                "strategy_name": selection.get("strategy"), "ranking_configuration": ranking_configuration,
                "ranking_configuration_sha256": sha256_bytes(canonical_json_bytes(ranking_configuration)),
                "feature_configuration": ranking_configuration["feature_configuration"],
                "random_seed": selection.get("random_seed"), "k": selection.get("target_claim_limit_k"),
                "tie_breaking": (run_manifest.get("selector") or {}).get("tie_breaking"),
                "selected_claims_in_rank_order": selection.get("selected_claims", []),
                "eligible_pool_sha256": selection.get("eligible_pool_sha256"),
                "image_identity_sha256": row["canonical_identity"]["sha256"],
                "caption_bank_sha256": selection.get("caption_bank_sha256"),
                "run_hash": run_manifest.get("run_hash"), "run_uuid": run_manifest.get("run_uuid")}
        alignment_source=PROJECT_ROOT / "src/text_matching.py"
        alignment_version="text_matching.py@sha256:"+sha256_file(alignment_source) if alignment_source.is_file() else "unavailable"
        claim_provenance=[{"claim_id":claim.get("claim_id"),
                           "assertion_text":claim.get("claim") or claim.get("text") or claim.get("assertion_text"),
                           "semantic_slot":claim.get("assertion_key"),
                           "identity_group":claim.get("semantic_group_id"),
                           "parser_version":(run_manifest.get("implementation_versions") or {}).get("claim_parser"),
                           "alignment_version":alignment_version,
                           "eligibility_status":"eligible",
                           "eligibility_rationale":"present in the run's frozen eligible_target_pool",
                           "frozen_pool_membership":True} for claim in claims]
        transformed_captions={key:value for key,value in raw_captions.items() if key!="original"}
        images.append({"image_id": image_id, "source_id": row.get("source_image_id") or row.get("source_id"),
            "dataset_id": row.get("dataset_id"), "path": (Path("research") / Path(row["path"])).as_posix(),
            "source_url": row.get("original_url"), "landing_url": row.get("landing_url"), "creator": row.get("author"),
            "license": row.get("license"), "license_url": row.get("license_url"),
            "rights_verified": row.get("rights_verified") is True, "source_verified": row.get("source_verified") is True,
            "inclusion_status": "included", "category": row.get("category"),
            "file_sha256": row["file_sha256_actual"], "pixel_sha256": row["canonical_identity"]["pixel_sha256"],
            "image_identity_sha256": row["canonical_identity"]["sha256"],
            "width": row["canonical_identity"]["width"], "height": row["canonical_identity"]["height"],
            "color_representation": "RGB", "caption_bank": caption_bank,
            "original_global_caption": raw_captions.get("original"),
            "transformed_global_captions": transformed_captions,
            "caption_bank_sha256": selections["E"].get("caption_bank_sha256"),
            "eligible_claims": claims, "eligible_pool_sha256": selections["E"].get("eligible_pool_sha256"),
            "eligible_claims_content_sha256": selections["E"].get("eligible_claims_content_sha256"),
            "parser_version": (run_manifest.get("implementation_versions") or {}).get("claim_parser"),
            "alignment_version": alignment_version,"claim_provenance":claim_provenance,
            "strategies": strategies})
    artifacts = {name: {"path": (run_root / name).relative_to(project).as_posix(), "sha256": sha256_file(run_root / name)}
                 for name in ("run_manifest.json", "records.jsonl", "predictions.jsonl")}
    config_bytes = canonical_json_bytes(run_manifest.get("configuration") or {})
    freeze = {"schema": "tavci-experiment-freeze-v2", "freeze_status": "complete",
        "annotation_protocol_provenance": {field: protocol[field] for field in PROVENANCE_FIELDS},
        "dataset": {"manifest_path": dataset_path.relative_to(project).as_posix(),
                    "manifest_sha256": dataset_summary["manifest_sha256"], "expected_image_count": 24,
                    "categories": dataset_summary["category_counts"]},
        "run_identity": {"run_manifest_path": artifacts["run_manifest.json"]["path"],
                         "run_manifest_sha256": artifacts["run_manifest.json"]["sha256"],
                         "records_path": artifacts["records.jsonl"]["path"], "records_sha256": artifacts["records.jsonl"]["sha256"],
                         "predictions_path": artifacts["predictions.jsonl"]["path"], "predictions_sha256": artifacts["predictions.jsonl"]["sha256"],
                         "run_hash": run_manifest["run_hash"], "run_uuid": run_manifest["run_uuid"]},
        "image_identity_policy": {"preprocessing": f"{INFERENCE_IMAGE_PREPROCESSING_POLICY}; shared src.vision_types.prepare_inference_image_rgb",
            "identity_schema": "tavci-original-image-identity-v1",
            "color_representation": "RGB", "dimensions_bound": True},
        "images": images, "software_environment": readiness["software_environment"],
        "created_by_tool": "src.tavci_freeze.build_freeze"}
    digest = freeze_digest(freeze)
    freeze["freeze_sha256"] = digest
    freeze["freeze_id"] = "tavci-freeze-v2-" + digest[:16]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(json.dumps(freeze, ensure_ascii=False, indent=2).encode("utf-8") + b"\n")
    return freeze


def verify_freeze(freeze_path: str | Path, protocol_path: str | Path | None = None,
                  template_path: str | Path | None = None, guide_path: str | Path | None = None,
                  analysis_plan_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(freeze_path).resolve()
    freeze = json.loads(path.read_text(encoding="utf-8"))
    issues: list[str] = []
    if freeze.get("schema") != "tavci-experiment-freeze-v2" or freeze.get("freeze_status") != "complete":
        issues.append("freeze schema or status is not complete")
    expected_identity_policy={"preprocessing":f"{INFERENCE_IMAGE_PREPROCESSING_POLICY}; shared src.vision_types.prepare_inference_image_rgb",
        "identity_schema":"tavci-original-image-identity-v1","color_representation":"RGB","dimensions_bound":True}
    if freeze.get("image_identity_policy")!=expected_identity_policy:
        issues.append("freeze image identity policy is missing or does not match inference preprocessing")
    digest = freeze_digest(freeze)
    if digest != freeze.get("freeze_sha256") or freeze.get("freeze_id") != "tavci-freeze-v2-" + digest[:16]:
        issues.append("freeze content digest or ID mismatch")
    current = load_protocol_provenance(protocol_path, template_path, guide_path, analysis_plan_path)
    protocol = freeze.get("annotation_protocol_provenance") or {}
    for field in PROVENANCE_FIELDS:
        if str(protocol.get(field) or "") != str(current[field]):
            issues.append(f"current protocol/template no longer matches freeze: {field}")
    images = freeze.get("images", [])
    image_ids = [str(item.get("image_id") or "") for item in images]
    if len(images) != 24 or len(image_ids) != len(set(image_ids)) or any(not item for item in image_ids):
        issues.append("freeze must contain exactly 24 unique image IDs")
    category_counts: dict[str, int] = {}
    for item in images:
        category = str(item.get("category") or "")
        category_counts[category] = category_counts.get(category, 0) + 1
    if set(category_counts) != set(EXPECTED_CATEGORIES) or any(category_counts.get(category) != 4 for category in EXPECTED_CATEGORIES):
        issues.append(f"freeze category counts are invalid: {category_counts}")
    dataset = freeze.get("dataset") or {}
    dataset_manifest = (PROJECT_ROOT / str(dataset.get("manifest_path") or "")).resolve()
    try:
        dataset_manifest.relative_to(PROJECT_ROOT.resolve())
    except ValueError:
        issues.append("frozen dataset manifest path escapes canonical project root")
    if not dataset_manifest.is_file() or sha256_file(dataset_manifest) != dataset.get("manifest_sha256"):
        issues.append("frozen dataset manifest missing or hash mismatch")
    else:
        try:
            current_rows, current_issues, _ = _load_dataset(dataset_manifest)
            issues.extend(current_issues)
            current_by_id = {str(item.get("image_id")): item for item in current_rows}
            for frozen in images:
                current_image = current_by_id.get(str(frozen.get("image_id")))
                if current_image is None or current_image.get("file_sha256_actual") != frozen.get("file_sha256"):
                    issues.append(f"{frozen.get('image_id')}: frozen image no longer matches source manifest")
        except Exception as exc:
            issues.append(f"frozen dataset manifest cannot be revalidated: {type(exc).__name__}: {exc}")
    for image in images:
        image_id = str(image.get("image_id") or "")
        if not image.get("source_id") or image.get("source_verified") is not True or image.get("rights_verified") is not True:
            issues.append(f"{image_id}: source or usage-rights identity is incomplete")
        image_path = (PROJECT_ROOT / str(image.get("path") or "")).resolve()
        try:
            image_path.relative_to((PROJECT_ROOT / "research/pilot_images").resolve())
        except ValueError:
            issues.append(f"{image_id}: frozen image path escapes pilot_images")
            continue
        if not image_path.is_file() or sha256_file(image_path) != image.get("file_sha256"):
            issues.append(f"{image_id}: frozen image file missing or hash mismatch")
        else:
            try:
                with Image.open(image_path) as opened:
                    opened.load()
                    identity = canonical_original_image_identity(prepare_inference_image_rgb(opened)).to_dict()
                if identity.get("pixel_sha256") != image.get("pixel_sha256") or identity.get("sha256") != image.get("image_identity_sha256"):
                    issues.append(f"{image_id}: frozen canonical RGB identity mismatch")
            except Exception as exc:
                issues.append(f"{image_id}: image validation error {type(exc).__name__}: {exc}")
        claims = image.get("eligible_claims", [])
        claim_ids = [str(claim.get("claim_id") or "") for claim in claims]
        if not claims or any(not claim_id for claim_id in claim_ids) or len(claim_ids) != len(set(claim_ids)):
            issues.append(f"{image_id}: frozen eligible claim IDs are missing or duplicated")
        pool_hash = sha256_bytes(canonical_json_bytes(sorted(str(claim.get("assertion_key") or "") for claim in claims)))
        content_hash = sha256_bytes(canonical_json_bytes(sorted(claims, key=lambda claim:(str(claim.get("claim_id") or ""),
            str(claim.get("assertion_key") or ""), str(claim.get("text") or claim.get("claim") or "")))))
        if pool_hash != image.get("eligible_pool_sha256") or content_hash != image.get("eligible_claims_content_sha256"):
            issues.append(f"{image_id}: frozen eligible-pool hash mismatch")
        captions = {str(row.get("transformation_condition")):str(row.get("caption") or "") for row in image.get("caption_bank", [])}
        if not captions or sha256_bytes(canonical_json_bytes(captions)) != image.get("caption_bank_sha256"):
            issues.append(f"{image_id}: frozen caption-bank hash mismatch")
        if image.get("original_global_caption") != captions.get("original"):
            issues.append(f"{image_id}: explicit original-caption field disagrees with caption bank")
        expected_transformed={key:value for key,value in captions.items() if key!="original"}
        if image.get("transformed_global_captions") != expected_transformed:
            issues.append(f"{image_id}: transformed-caption field disagrees with caption bank")
        claim_provenance=image.get("claim_provenance") or []
        provenance_ids=[str(item.get("claim_id") or "") for item in claim_provenance]
        if set(provenance_ids)!=set(claim_ids) or len(provenance_ids)!=len(set(provenance_ids)) or any(
            not item.get("assertion_text") or not item.get("semantic_slot") or not item.get("parser_version") or
            not item.get("alignment_version") or item.get("frozen_pool_membership") is not True for item in claim_provenance):
            issues.append(f"{image_id}: per-claim parser/alignment/eligibility provenance is incomplete")
        strategies = image.get("strategies") or {}
        if set(strategies) != {"E", "F", "G"}:
            issues.append(f"{image_id}: freeze must contain E, F, and G strategy records")
            continue
        ks = {str(strategies[c].get("k")) for c in "EFG"}
        pool_hashes = {str(strategies[c].get("eligible_pool_sha256")) for c in "EFG"}
        caption_hashes = {str(strategies[c].get("caption_bank_sha256")) for c in "EFG"}
        if len(ks) != 1 or "None" in ks or len(pool_hashes) != 1 or len(caption_hashes) != 1:
            issues.append(f"{image_id}: E/F/G K, pool, or caption-bank identity mismatch")
        for condition in "EFG":
            strategy=strategies[condition]
            selection = strategy.get("selected_claims_in_rank_order", [])
            selected_ids = [str(item.get("claim_id") or "") for item in selection]
            if len(selected_ids) != len(set(selected_ids)) or not set(selected_ids).issubset(set(claim_ids)):
                issues.append(f"{image_id}/{condition}: frozen selection has duplicate or out-of-pool claims")
            if len(selected_ids) != int(strategy.get("k") or 0):
                issues.append(f"{image_id}/{condition}: selected target count differs from K")
            ranking_hash=sha256_bytes(canonical_json_bytes(strategy.get("ranking_configuration") or {}))
            if not strategy.get("ranking_configuration_sha256") or strategy.get("ranking_configuration_sha256")!=ranking_hash:
                issues.append(f"{image_id}/{condition}: ranking configuration hash mismatch")
            if not strategy.get("tie_breaking") or not strategy.get("run_uuid"):
                issues.append(f"{image_id}/{condition}: strategy tie-break or run identity is missing")
            if strategy.get("eligible_pool_sha256")!=image.get("eligible_pool_sha256") or strategy.get("caption_bank_sha256")!=image.get("caption_bank_sha256"):
                issues.append(f"{image_id}/{condition}: strategy pool/caption identity differs from image freeze")
    verified_run_manifest_path = None
    for artifact_name, path_key, hash_key in (("run manifest", "run_manifest_path", "run_manifest_sha256"),
        ("records", "records_path", "records_sha256"), ("predictions", "predictions_path", "predictions_sha256")):
        artifact = freeze.get("run_identity") or {}
        source = (PROJECT_ROOT / str(artifact.get(path_key) or "")).resolve()
        try:
            source.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            issues.append(f"frozen {artifact_name} path escapes canonical project root")
            continue
        if not source.is_file() or sha256_file(source) != artifact.get(hash_key):
            issues.append(f"frozen {artifact_name} artifact missing or hash mismatch")
        elif artifact_name == "run manifest":
            verified_run_manifest_path = source
    environment = freeze.get("software_environment") or {}
    for rel, expected_hash in (environment.get("source_sha256_manifest") or {}).items():
        source=(PROJECT_ROOT / str(rel)).resolve()
        try:
            source.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            issues.append(f"frozen source path escapes canonical project root: {rel}")
            continue
        if not source.is_file() or sha256_file(source)!=expected_hash: issues.append(f"frozen source file missing or changed: {rel}")
    for rel, expected_hash in (environment.get("configuration_sha256_manifest") or {}).items():
        source=(PROJECT_ROOT / str(rel)).resolve()
        try:
            source.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            issues.append(f"frozen configuration path escapes canonical project root: {rel}")
            continue
        if not source.is_file() or sha256_file(source)!=expected_hash: issues.append(f"frozen configuration missing or changed: {rel}")
    for rel, expected_hash in (environment.get("dependency_sha256_manifest") or {}).items():
        source=(PROJECT_ROOT / str(rel)).resolve()
        try:
            source.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            issues.append(f"frozen dependency path escapes canonical project root: {rel}")
            continue
        if not source.is_file() or sha256_file(source)!=expected_hash: issues.append(f"frozen dependency input missing or changed: {rel}")
    for artifact, identity in (environment.get("protocol_artifact_files") or {}).items():
        source=(PROJECT_ROOT / str(identity.get("path") or "")).resolve()
        try:
            source.relative_to(PROJECT_ROOT.resolve())
        except ValueError:
            issues.append(f"frozen {artifact} provenance path escapes canonical project root")
            continue
        if not source.is_file() or sha256_file(source)!=identity.get("sha256"):
            issues.append(f"frozen {artifact} provenance file missing or changed")
    if verified_run_manifest_path is not None:
        try:
            run_manifest=json.loads(verified_run_manifest_path.read_text(encoding="utf-8"))
            config_hash=sha256_bytes(canonical_json_bytes(run_manifest.get("configuration") or {}))
            current_environment=_environment(run_manifest,config_hash,verified_run_manifest_path.parent)
            for key in ("source_sha256_manifest","configuration_sha256_manifest","dependency_sha256_manifest",
                        "protocol_artifact_files","effective_run_configuration_sha256","python_version",
                        "library_versions","platform_identity","runtime_provenance","model_identity",
                        "model_weight_hashes_when_available","runner_version"):
                if environment.get(key)!=current_environment.get(key):
                    issues.append(f"frozen software environment differs from current run environment: {key}")
        except Exception as exc:
            issues.append(f"current software environment inventory cannot be verified: {type(exc).__name__}: {exc}")
    return {"freeze_id": freeze.get("freeze_id"), "freeze_sha256": freeze.get("freeze_sha256"),
            "valid": not issues, "issues": issues}
