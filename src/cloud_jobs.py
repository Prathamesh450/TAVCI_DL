"""Portable, consent-gated Kaggle batch job packaging and result validation."""
from __future__ import annotations

import hashlib
import io
import json
import re
import subprocess
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from PIL import Image, UnidentifiedImageError

from .model_registry import CATALOG
from .tavci import DEFAULT_TRANSFORMATIONS

SCHEMA_VERSION = "1.0"
PROJECT_VERSION = "TAVCI-Phase2B"
SUPPORTED_GENERATORS = ("smolvlm", "qwen2.5-vl-3b", "qwen2.5-vl-7b")
SUPPORTED_VERIFIERS = ("none", "smolvlm", "llava-1.5-7b", "qwen2.5-vl-3b", "qwen2.5-vl-7b")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_IMAGE_BYTES = 100 * 1024 * 1024
_MAX_JOB_BYTES = 512 * 1024 * 1024


class CloudJobError(ValueError):
    """Invalid, unsafe, mismatched, or non-consented cloud job data."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_git_commit(root: Path) -> str | None:
    """Return HEAD if this copy is in Git; never require Git or network access."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = r.stdout.strip()
    return value if r.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", value) else None


def _image_info(data: bytes) -> Tuple[int, int]:
    if not data or len(data) > _MAX_IMAGE_BYTES:
        raise CloudJobError("image is empty or exceeds the 100 MiB per-image job limit")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            return int(im.width), int(im.height)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise CloudJobError(f"unsupported or invalid image bytes: {exc}") from exc


def _revision_for(key: str) -> str:
    spec = CATALOG[key]
    revision = spec.revision
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise CloudJobError(f"model {key!r} has no immutable 40-character catalog revision")
    return revision


def build_job_manifest(
    images: Sequence[Tuple[str, bytes]], *, model_key: str, quantization: str,
    cloud_upload_confirmed: bool, verifier_key: str = "none", category_hint: str | None = None,
    enable_enhancement: bool = True, enable_tavci: bool = False,
    transformations: Sequence[str] = DEFAULT_TRANSFORMATIONS,
    tavci_targeted_claim_limit: int = 4, tavci_extra_call_budget: int = 6,
    tavci_use_grounder: bool = False, tavci_use_ocr: bool = False,
    evaluation_settings: Mapping[str, Any] | None = None,
    project_root: Path | None = None,
) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    """Create a schema-valid manifest and hashed archive members; no network transfer occurs here."""
    if not cloud_upload_confirmed:
        raise CloudJobError("explicit cloud-upload consent is required before packaging image bytes")
    if model_key not in SUPPORTED_GENERATORS:
        raise CloudJobError(f"unsupported generator {model_key!r}; choose one of {SUPPORTED_GENERATORS}")
    if verifier_key not in SUPPORTED_VERIFIERS:
        raise CloudJobError(f"unsupported verifier {verifier_key!r}")
    if model_key == "smolvlm" and quantization != "none":
        raise CloudJobError("SmolVLM profile is full precision; quantization must be 'none'")
    if quantization not in {"none", "4bit", "8bit"}:
        raise CloudJobError("quantization must be none, 4bit, or 8bit")
    if verifier_key != "none" and CATALOG[verifier_key].family == CATALOG[model_key].family:
        raise CloudJobError("generator and verifier must be from different model families")
    allowed_transforms = set(DEFAULT_TRANSFORMATIONS)
    if len(set(transformations)) != len(transformations) or not set(transformations) <= allowed_transforms:
        raise CloudJobError("unknown or duplicate enhancement transformation")
    if not images:
        raise CloudJobError("a cloud job must include at least one image")
    if not 0 <= int(tavci_targeted_claim_limit) <= 20 or not 0 <= int(tavci_extra_call_budget) <= 100:
        raise CloudJobError("TAVCI claim/call budgets are outside safe bounds")

    model = CATALOG[model_key]
    verifier = CATALOG[verifier_key] if verifier_key != "none" else None
    manifest_images, files = [], {}
    seen_hashes = set()
    aggregate_bytes = 0
    for index, (name, raw) in enumerate(images, 1):
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise CloudJobError(f"unsupported image extension for item {index}")
        digest = sha256_bytes(raw)
        aggregate_bytes += len(raw)
        if aggregate_bytes > _MAX_JOB_BYTES:
            raise CloudJobError("job images exceed the 512 MiB aggregate limit")
        if digest in seen_hashes:
            raise CloudJobError("duplicate image content is not accepted in one job")
        seen_hashes.add(digest)
        width, height = _image_info(raw)
        image_id = f"image-{index:04d}-{digest[:16]}"
        archive_name = f"images/{image_id}{suffix}"
        files[archive_name] = raw
        manifest_images.append({"image_id": image_id, "sha256": digest, "width": width,
                                "height": height, "archive_path": archive_name})

    root = project_root or Path(__file__).resolve().parents[1]
    manifest: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "job_id": str(uuid.uuid4()),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project": {"version": PROJECT_VERSION, "git_commit": current_git_commit(root)},
        "execution_target": "kaggle_batch",
        "cloud_upload_consent": {"confirmed": True, "destination": "Kaggle private notebook runtime"},
        "generator": {"model_key": model_key, "model_id": model.model_id,
                      "revision": _revision_for(model_key), "quantization": quantization,
                      "device_requirement": "cuda", "dtype_preference": "auto"},
        "verifier": {"enabled": verifier is not None, "model_key": verifier_key,
                     "model_id": verifier.model_id if verifier else None,
                     "revision": _revision_for(verifier_key) if verifier else None,
                     "quantization": "none" if verifier else None},
        "images": manifest_images,
        "prompt_configuration": {"category_hint": category_hint, "effort": "balanced", "max_new_tokens": 300},
        "enhancement_configuration": {"enabled": bool(enable_enhancement), "tavci_enabled": bool(enable_tavci),
                                       "transformations": list(transformations),
                                       "targeted_claim_limit": int(tavci_targeted_claim_limit),
                                       "extra_call_budget": int(tavci_extra_call_budget),
                                       "use_grounder": bool(tavci_use_grounder), "use_ocr": bool(tavci_use_ocr)},
        "evaluation_settings": dict(evaluation_settings or {"kind": "smoke", "max_images": len(images)}),
    }
    validate_job_manifest(manifest)
    return manifest, files


def validate_job_manifest(manifest: Mapping[str, Any]) -> None:
    """Strict semantic checks for manifests; manifests are data, never executable instructions."""
    if not isinstance(manifest, Mapping) or manifest.get("schema_version") != SCHEMA_VERSION:
        raise CloudJobError("unsupported cloud job schema version")
    _require_keys(manifest, {"schema_version", "job_id", "created_at_utc", "project", "execution_target",
        "cloud_upload_consent", "generator", "verifier", "images", "prompt_configuration",
        "enhancement_configuration", "evaluation_settings"}, "manifest")
    if not isinstance(manifest.get("job_id"), str) or not re.fullmatch(r"[0-9a-f-]{36}", manifest["job_id"]):
        raise CloudJobError("invalid job_id")
    if manifest.get("execution_target") != "kaggle_batch":
        raise CloudJobError("execution_target must be kaggle_batch")
    consent = manifest.get("cloud_upload_consent")
    _require_keys(consent, {"confirmed", "destination"}, "cloud consent")
    if not isinstance(consent, Mapping) or consent.get("confirmed") is not True or consent.get("destination") != "Kaggle private notebook runtime":
        raise CloudJobError("manifest is missing explicit Kaggle cloud-upload consent")
    project = manifest.get("project")
    _require_keys(project, {"version", "git_commit"}, "project")
    if not isinstance(project, Mapping) or project.get("version") != PROJECT_VERSION:
        raise CloudJobError("project version is incompatible with this runtime")
    commit = project.get("git_commit")
    if commit is not None and (not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit)):
        raise CloudJobError("project git_commit must be null or an immutable 40-character commit")
    generator = manifest.get("generator")
    _require_keys(generator, {"model_key", "model_id", "revision", "quantization", "device_requirement", "dtype_preference"}, "generator")
    if not isinstance(generator, Mapping) or generator.get("model_key") not in SUPPORTED_GENERATORS:
        raise CloudJobError("unsupported generator in job manifest")
    model_key = generator["model_key"]
    spec = CATALOG[model_key]
    if generator.get("model_id") != spec.model_id or generator.get("revision") != _revision_for(model_key):
        raise CloudJobError("generator model identifier or immutable revision does not match this catalog")
    if generator.get("device_requirement") != "cuda" or generator.get("quantization") not in {"none", "4bit", "8bit"}:
        raise CloudJobError("invalid device or quantization request")
    if model_key == "smolvlm" and generator.get("quantization") != "none":
        raise CloudJobError("SmolVLM does not accept quantized cloud profiles")
    verifier = manifest.get("verifier")
    _require_keys(verifier, {"enabled", "model_key", "model_id", "revision", "quantization"}, "verifier")
    if not isinstance(verifier, Mapping) or not isinstance(verifier.get("enabled"), bool):
        raise CloudJobError("invalid verifier configuration")
    if verifier["enabled"]:
        vk = verifier.get("model_key")
        if vk not in SUPPORTED_VERIFIERS or vk == "none" or vk not in CATALOG:
            raise CloudJobError("unsupported verifier model")
        vspec = CATALOG[vk]
        if vspec.family == spec.family or verifier.get("model_id") != vspec.model_id or verifier.get("revision") != _revision_for(vk):
            raise CloudJobError("verifier provenance/family is invalid or not independent")
    elif any(verifier.get(k) is not None for k in ("model_id", "revision")):
        raise CloudJobError("disabled verifier must not carry model provenance")
    images = manifest.get("images")
    if not isinstance(images, list) or not images or len(images) > 1000:
        raise CloudJobError("manifest must contain 1-1000 image records")
    ids, paths, hashes = set(), set(), set()
    for item in images:
        if not isinstance(item, Mapping):
            raise CloudJobError("invalid image manifest record")
        _require_keys(item, {"image_id", "sha256", "width", "height", "archive_path"}, "image record")
        iid, digest, path = item.get("image_id"), item.get("sha256"), item.get("archive_path")
        pure = PurePosixPath(path) if isinstance(path, str) else None
        if (not isinstance(iid, str) or not re.fullmatch(r"image-\d{4}-[0-9a-f]{16}", iid) or
                not isinstance(digest, str) or not _SHA256.fullmatch(digest) or not isinstance(path, str) or
                pure is None or pure.is_absolute() or ".." in pure.parts or pure.parts[0] != "images" or
                pure.suffix.lower() not in IMAGE_SUFFIXES or pure.name != f"{iid}{pure.suffix.lower()}" or
                not isinstance(item.get("width"), int) or not isinstance(item.get("height"), int) or
                item["width"] < 1 or item["height"] < 1):
            raise CloudJobError("invalid image record, path, dimensions, or SHA-256")
        if iid in ids or digest in hashes or path in paths:
            raise CloudJobError("duplicate image record")
        ids.add(iid); hashes.add(digest); paths.add(path)
    prompt, enhancement = manifest.get("prompt_configuration"), manifest.get("enhancement_configuration")
    _require_keys(prompt, {"category_hint", "effort", "max_new_tokens"}, "prompt configuration")
    _require_keys(enhancement, {"enabled", "tavci_enabled", "transformations", "targeted_claim_limit",
        "extra_call_budget", "use_grounder", "use_ocr"}, "enhancement configuration")
    if not isinstance(prompt, Mapping) or prompt.get("max_new_tokens") != 300 or prompt.get("effort") not in {"fast", "balanced", "deep"}:
        raise CloudJobError("unsupported prompt configuration")
    if not isinstance(enhancement, Mapping) or not isinstance(enhancement.get("enabled"), bool) or not isinstance(enhancement.get("tavci_enabled"), bool):
        raise CloudJobError("invalid enhancement configuration")
    transforms = enhancement.get("transformations")
    if not isinstance(transforms, list) or len(set(transforms)) != len(transforms) or not set(transforms) <= set(DEFAULT_TRANSFORMATIONS):
        raise CloudJobError("invalid transformation list")
    if not isinstance(manifest.get("evaluation_settings"), Mapping) or len(json.dumps(manifest["evaluation_settings"])) > 8192:
        raise CloudJobError("evaluation_settings must be an object")


def _require_keys(value: Any, expected: set[str], label: str) -> None:
    if not isinstance(value, Mapping):
        raise CloudJobError(f"invalid {label}")
    if set(value) != expected:
        raise CloudJobError(f"{label} contains missing or unexpected fields")


def _safe_zip_members(zf: zipfile.ZipFile, *, max_total: int = _MAX_JOB_BYTES) -> Dict[str, zipfile.ZipInfo]:
    result: Dict[str, zipfile.ZipInfo] = {}
    total = 0
    for info in zf.infolist():
        name = info.filename
        pure = PurePosixPath(name)
        if (name in result or pure.is_absolute() or ".." in pure.parts or "\\" in name or
                info.is_dir() or info.file_size < 0 or info.file_size > max_total):
            raise CloudJobError("unsafe, duplicate, directory, or oversized ZIP member")
        total += info.file_size
        if total > max_total:
            raise CloudJobError("archive exceeds the 512 MiB uncompressed size limit")
        result[name] = info
    return result


def make_job_archive(manifest: Mapping[str, Any], files: Mapping[str, bytes]) -> bytes:
    validate_job_manifest(manifest)
    expected = {item["archive_path"] for item in manifest["images"]}
    if set(files) != expected:
        raise CloudJobError("job archive image members do not match the manifest")
    if sum(len(v) for v in files.values()) > _MAX_JOB_BYTES:
        raise CloudJobError("job images exceed the 512 MiB aggregate limit")
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        for path, data in files.items():
            zf.writestr(path, data)
    return out.getvalue()


def read_job_archive(source: bytes | Path) -> Tuple[Dict[str, Any], Dict[str, bytes]]:
    raw = source.read_bytes() if isinstance(source, Path) else source
    if len(raw) > _MAX_JOB_BYTES:
        raise CloudJobError("job bundle exceeds the 512 MiB limit")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = _safe_zip_members(zf)
            if "manifest.json" not in members:
                raise CloudJobError("job archive is missing manifest.json")
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            validate_job_manifest(manifest)
            expected = {"manifest.json", *(item["archive_path"] for item in manifest["images"])}
            if set(members) != expected:
                raise CloudJobError("job archive contains missing or unexpected files")
            files = {}
            for item in manifest["images"]:
                data = zf.read(item["archive_path"])
                if sha256_bytes(data) != item["sha256"]:
                    raise CloudJobError(f"image hash mismatch for {item['image_id']}")
                width, height = _image_info(data)
                if (width, height) != (item["width"], item["height"]):
                    raise CloudJobError(f"image dimensions mismatch for {item['image_id']}")
                files[item["archive_path"]] = data
            return dict(manifest), files
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CloudJobError(f"invalid job archive: {exc}") from exc


def expected_result_binding(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    validate_job_manifest(manifest)
    g = manifest["generator"]
    return {"job_id": manifest["job_id"], "project_version": manifest["project"]["version"],
            "project_commit": manifest["project"].get("git_commit"), "model_key": g["model_key"],
            "model_id": g["model_id"], "requested_revision": g["revision"],
            "quantization_requested": g["quantization"]}


def validate_result_payload(manifest: Mapping[str, Any], result: Mapping[str, Any]) -> None:
    expected = expected_result_binding(manifest)
    if not isinstance(result, Mapping) or any(result.get(k) != v for k, v in expected.items()):
        raise CloudJobError("result job/project/model/revision/quantization provenance mismatch")
    if result.get("schema_version") != SCHEMA_VERSION or result.get("execution_target") != "kaggle_batch":
        raise CloudJobError("result schema or execution target is invalid")
    status = result.get("status")
    if status not in {"completed", "partial", "preflight_failed", "failed"}:
        raise CloudJobError("unknown job result status")
    records = result.get("image_results")
    expected_images = {i["image_id"]: i["sha256"] for i in manifest["images"]}
    if not isinstance(records, list) or len(records) != len(expected_images):
        raise CloudJobError("result image count does not match the manifest")
    seen = set()
    for record in records:
        if not isinstance(record, Mapping) or record.get("image_id") not in expected_images or record.get("image_id") in seen:
            raise CloudJobError("result contains unknown or duplicate image identifiers")
        iid = record["image_id"]; seen.add(iid)
        if record.get("image_sha256") != expected_images[iid]:
            raise CloudJobError(f"image hash mismatch for result {iid}")
        if record.get("status") not in {"completed", "failed", "not_run"}:
            raise CloudJobError(f"invalid per-image status for {iid}")
        provenance = record.get("model_provenance")
        if not isinstance(provenance, Mapping):
            raise CloudJobError(f"missing model provenance for {iid}")
        expected_ver = manifest["verifier"]
        if (provenance.get("model_key") != expected["model_key"] or provenance.get("model_id") != expected["model_id"] or
                provenance.get("requested_revision") != expected["requested_revision"] or
                provenance.get("quantization_requested") != expected["quantization_requested"] or
                provenance.get("verifier_key") != expected_ver["model_key"] or
                provenance.get("verifier_revision_requested") != expected_ver["revision"]):
            raise CloudJobError(f"model provenance mismatch for {iid}")
        if record["status"] == "completed":
            if record.get("real_inference") is not True or provenance.get("resolved_revision") != expected["requested_revision"]:
                raise CloudJobError(f"completed inference lacks genuine inference evidence or exact resolved revision for {iid}")
    if seen != set(expected_images):
        raise CloudJobError("result is missing one or more expected images")


def make_result_archive(manifest: Mapping[str, Any], result: Mapping[str, Any]) -> bytes:
    validate_result_payload(manifest, result)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
        zf.writestr("result.json", json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n")
    data = out.getvalue()
    if len(data) > _MAX_JOB_BYTES:
        raise CloudJobError("result archive exceeds the 512 MiB limit")
    return data


def validate_result_archive(job_source: bytes | Path, result_source: bytes | Path) -> Dict[str, Any]:
    manifest, _ = read_job_archive(job_source)
    raw = result_source.read_bytes() if isinstance(result_source, Path) else result_source
    if len(raw) > _MAX_JOB_BYTES:
        raise CloudJobError("result archive exceeds the 512 MiB limit")
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = _safe_zip_members(zf)
            if set(members) != {"manifest.json", "result.json"}:
                raise CloudJobError("result archive must contain only manifest.json and result.json")
            returned_manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            returned_result = json.loads(zf.read("result.json").decode("utf-8"))
            if returned_manifest != manifest:
                raise CloudJobError("returned manifest differs from the original job")
            validate_result_payload(manifest, returned_result)
            return dict(returned_result)
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CloudJobError(f"invalid result archive: {exc}") from exc


def read_images_from_job(manifest: Mapping[str, Any], files: Mapping[str, bytes]) -> Iterable[Tuple[Mapping[str, Any], bytes]]:
    validate_job_manifest(manifest)
    for record in manifest["images"]:
        data = files.get(record["archive_path"])
        if data is None or sha256_bytes(data) != record["sha256"]:
            raise CloudJobError(f"missing or mismatched input image: {record['image_id']}")
        yield record, data
