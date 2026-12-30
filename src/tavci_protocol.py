"""Canonical annotation, guide, template, and analysis-plan provenance."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ID = "TAVCI-CLAIM-ANNOTATION"
PROTOCOL_VERSION = "1.3.0"
PROTOCOL_RELATIVE_PATH = PROJECT_ROOT / "research/protocol/TAVCI_CLAIM_ANNOTATION_PROTOCOL_v1.3.0.json"
TEMPLATE_RELATIVE_PATH = PROJECT_ROOT / "docs/TAVCI_ANNOTATION_TEMPLATE_v3.0.0.csv"
GUIDE_RELATIVE_PATH = PROJECT_ROOT / "docs/TAVCI_ANNOTATION_GUIDE_v1.3.0.md"
ANALYSIS_PLAN_RELATIVE_PATH = PROJECT_ROOT / "research/protocol/TAVCI_STATISTICAL_ANALYSIS_PLAN_v1.0.0.json"

PROVENANCE_FIELDS = (
    "annotation_protocol_id", "annotation_protocol_version", "annotation_protocol_sha256",
    "annotation_template_version", "annotation_template_sha256",
    "annotation_guide_id", "annotation_guide_version", "annotation_guide_sha256",
    "analysis_plan_id", "analysis_plan_version", "analysis_plan_sha256",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _load_json(path: Path, label: str) -> tuple[dict[str, Any], bytes]:
    raw = path.read_bytes()
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid {label} JSON at {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} JSON at {path} must contain an object")
    return value, raw


def load_protocol_provenance(
    protocol_path: str | Path | None = None,
    template_path: str | Path | None = None,
    guide_path: str | Path | None = None,
    analysis_plan_path: str | Path | None = None,
) -> dict[str, str]:
    """Validate and hash all four prospective artifacts using exact file bytes."""
    files = {
        "protocol": Path(protocol_path) if protocol_path else PROTOCOL_RELATIVE_PATH,
        "template": Path(template_path) if template_path else TEMPLATE_RELATIVE_PATH,
        "guide": Path(guide_path) if guide_path else GUIDE_RELATIVE_PATH,
        "analysis": Path(analysis_plan_path) if analysis_plan_path else ANALYSIS_PLAN_RELATIVE_PATH,
    }
    protocol, protocol_raw = _load_json(files["protocol"], "annotation protocol")
    analysis, analysis_raw = _load_json(files["analysis"], "analysis plan")
    for label, path in files.items():
        if not path.is_file():
            raise FileNotFoundError(f"{label} artifact not found: {path}")

    with files["template"].open("r", encoding="utf-8-sig", newline="") as handle:
        nonempty_rows = [row for row in csv.reader(handle) if any(str(cell).strip() for cell in row)]
    if len(nonempty_rows) != 1:
        raise ValueError("annotation template must contain exactly one nonempty header row and no data rows")
    header = nonempty_rows[0]
    if not header or len(header) != len(set(header)):
        raise ValueError("annotation template must have a nonempty, unique header")
    if any(not name or name != name.strip() or any(mark in name for mark in ("\n", "\r", r"\n", r"\r", "<", ">", "&")) for name in header):
        raise ValueError("annotation template header contains a blank, malformed, or non-plain column name")
    required_header = set(PROVENANCE_FIELDS) | {
        "annotation_task_id", "adjudicator_id", "adjudication_timestamp", "adjudication_status",
        "adjudicated_truth", "adjudicated_importance", "adjudication_notes",
        "raw_annotations_sha256", "raw_response_archive_sha256", "adjudication_queue_sha256",
        "freeze_id", "freeze_sha256", "run_hash", "run_uuid", "caption_alignment_version",
    }
    missing = required_header - set(header)
    if missing:
        raise ValueError(f"annotation template lacks required identity/adjudication columns: {sorted(missing)}")

    protocol_id = str(protocol.get("protocol_id") or "")
    protocol_version = str(protocol.get("protocol_version") or "")
    template_version = str(protocol.get("annotation_template_version") or "")
    guide_id = str(protocol.get("annotation_guide_id") or "")
    guide_version = str(protocol.get("annotation_guide_version") or "")
    plan_reference = protocol.get("analysis_plan_reference")
    plan_id = str(protocol.get("analysis_plan_id") or "")
    plan_version = str(protocol.get("analysis_plan_version") or "")
    if (protocol_id, protocol_version) != (PROTOCOL_ID, PROTOCOL_VERSION):
        raise ValueError(f"unsupported prospective annotation protocol identity: {protocol_id!r} version {protocol_version!r}")
    if not all((template_version, guide_id, guide_version, plan_id, plan_version)):
        raise ValueError("protocol must declare template, guide, and analysis-plan identities")
    if "analysis_plan" in protocol:
        raise ValueError("protocol must reference, not duplicate, substantive statistical analysis settings")
    if not isinstance(plan_reference, dict):
        raise ValueError("protocol must reference the canonical statistical analysis plan")
    expected_plan_reference = {
        "id": str(analysis.get("analysis_plan_id", analysis.get("id")) or ""),
        "version": str(analysis.get("analysis_plan_version", analysis.get("version")) or ""),
        "canonical_path": str(analysis.get("canonical_path") or ""),
        "sha256": sha256_bytes(analysis_raw),
    }
    if set(plan_reference) != set(expected_plan_reference) or plan_reference != expected_plan_reference:
        raise ValueError("protocol analysis-plan reference differs from canonical plan identity, path, or exact-byte SHA-256")
    guide_text = files["guide"].read_text(encoding="utf-8")
    if f"Guide ID: {guide_id}" not in guide_text or f"Version: {guide_version}" not in guide_text:
        raise ValueError("annotation guide identity does not match protocol declaration")
    if analysis.get("analysis_plan_id", analysis.get("id")) != plan_id or analysis.get("analysis_plan_version", analysis.get("version")) != plan_version:
        raise ValueError("analysis plan identity does not match protocol declaration")

    result = {
        "annotation_protocol_id": protocol_id,
        "annotation_protocol_version": protocol_version,
        "annotation_protocol_sha256": sha256_bytes(protocol_raw),
        "annotation_template_version": template_version,
        "annotation_template_sha256": sha256_bytes(files["template"].read_bytes()),
        "annotation_guide_id": guide_id,
        "annotation_guide_version": guide_version,
        "annotation_guide_sha256": sha256_bytes(files["guide"].read_bytes()),
        "analysis_plan_id": plan_id,
        "analysis_plan_version": plan_version,
        "analysis_plan_sha256": sha256_bytes(analysis_raw),
        "annotation_protocol_path": str(files["protocol"]),
        "annotation_template_path": str(files["template"]),
        "annotation_guide_path": str(files["guide"]),
        "analysis_plan_path": str(files["analysis"]),
    }
    return result


def require_matching_provenance(actual: Mapping[str, Any], expected: Mapping[str, Any], *, context: str) -> None:
    missing = [field for field in PROVENANCE_FIELDS if not str(actual.get(field) or "").strip()]
    if missing:
        raise ValueError(f"{context} is missing annotation provenance fields: {', '.join(missing)}")
    mismatched = [field for field in PROVENANCE_FIELDS if str(actual.get(field)) != str(expected.get(field))]
    if mismatched:
        raise ValueError(f"{context} annotation provenance mismatch: {', '.join(mismatched)}")
