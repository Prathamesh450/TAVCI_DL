"""Build a deterministic offline parser-v7 inventory from saved caption records.

This utility reads JSONL captions and the frozen dataset manifest only. It does
not open image bytes, call a model, or run the E/F/G selector or verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.claim_verifier import LEGACY_CLAIM_PARSER_VERSION, ClaimExtractor


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(row)
    return rows


def build_inventory(manifest_path: Path, records_path: Path, condition: str = "B") -> dict[str, Any]:
    manifest_rows = _read_jsonl(manifest_path)
    run_rows = [row for row in _read_jsonl(records_path) if row.get("condition") == condition]
    captions_by_image: Dict[str, Mapping[str, Any]] = {}
    for row in run_rows:
        image_id = str(row.get("image_id") or "")
        if image_id in captions_by_image:
            raise ValueError(f"more than one saved condition-{condition} record for image {image_id!r}")
        captions = row.get("raw_captions")
        captions_by_image[image_id] = captions if isinstance(captions, Mapping) else {}

    # This inventory is explicitly a historical v7 replay. Do not make it
    # follow the current default parser version when the latter advances.
    extractor = ClaimExtractor(parser_version=LEGACY_CLAIM_PARSER_VERSION)
    image_items = []
    all_unique_keys: set[str] = set()
    total_occurrences: Counter[str] = Counter()
    total_unique: Counter[str] = Counter()
    processed_images = 0
    processed_views = 0
    for image in sorted(manifest_rows, key=lambda item: str(item.get("image_id", ""))):
        image_id = str(image.get("image_id") or "")
        captions = captions_by_image.get(image_id)
        if not captions:
            image_items.append({
                "image_id": image_id,
                "source_id": image.get("source_image_id"),
                "caption_status": "no_saved_caption_for_image",
                "caption_views_processed": 0,
                "parser_accepted_assertion_occurrences_by_kind": {},
                "distinct_parser_assertions_by_kind": {},
                "distinct_assertion_keys": [],
                "claims_with_explicit_entity_identity": 0,
                "unresolved_or_ambiguous_dependencies": None,
                "dependency_assessment_status": "not_assessed_without_original_image_grounding",
                "grounding_failures": None,
                "grounding_status": "not_run",
                "parsing_failures": 0,
            })
            continue
        accepted_counts: Counter[str] = Counter()
        unique_by_key = {}
        per_view = {}
        parse_failures = []
        for view_id, caption in sorted(captions.items(), key=lambda pair: str(pair[0])):
            if not isinstance(caption, str):
                parse_failures.append({"view_id": str(view_id), "reason": "caption is not a string"})
                continue
            try:
                claims = extractor.extract(caption, candidate=str(view_id))
            except Exception as exc:  # report malformed local source rows; no network retry
                parse_failures.append({"view_id": str(view_id), "reason": f"{type(exc).__name__}: {exc}"})
                continue
            view_counts = Counter(claim.kind for claim in claims)
            accepted_counts.update(view_counts)
            per_view[str(view_id)] = dict(sorted(view_counts.items()))
            for claim in claims:
                unique_by_key.setdefault(claim.assertion_key, claim)
        unique_counts = Counter(claim.kind for claim in unique_by_key.values())
        processed_images += 1
        processed_views += len(per_view)
        total_occurrences.update(accepted_counts)
        total_unique.update(unique_counts)
        all_unique_keys.update(unique_by_key)
        image_items.append({
            "image_id": image_id,
            "source_id": image.get("source_image_id"),
            "caption_status": "historical_captions_replayed_offline",
            "caption_views_processed": len(per_view),
            "parser_accepted_assertion_occurrences_by_kind": dict(sorted(accepted_counts.items())),
            "distinct_parser_assertions_by_kind": dict(sorted(unique_counts.items())),
            "per_view_parser_accepted_counts_by_kind": per_view,
            "distinct_assertion_keys": sorted(unique_by_key),
            "claims_with_explicit_entity_identity": sum(bool(claim.entity_id) for claim in unique_by_key.values()),
            "unresolved_or_ambiguous_dependencies": None,
            "dependency_assessment_status": "not_assessed_without_original_image_grounding",
            "grounding_failures": None,
            "grounding_status": "not_run",
            "parsing_failures": len(parse_failures),
            "failure_details": parse_failures,
        })

    payload = {
        "schema": "tavci-parser-v7-offline-inventory-v1",
        "parser_version": LEGACY_CLAIM_PARSER_VERSION,
        "scope": "offline parser replay of saved caption text; no images opened, inference, grounding, verification, or selector execution",
        "dataset_manifest_path": manifest_path.as_posix(),
        "dataset_manifest_sha256": _sha256(manifest_path),
        "dataset_manifest_images": len(manifest_rows),
        "historical_records_path": records_path.as_posix(),
        "historical_records_sha256": _sha256(records_path),
        "historical_condition": condition,
        "images_with_saved_captions_processed": processed_images,
        "caption_views_processed": processed_views,
        "parser_accepted_assertion_occurrences_by_kind": dict(sorted(total_occurrences.items())),
        "distinct_parser_assertions_by_kind": dict(sorted(total_unique.items())),
        "total_parser_accepted_assertion_occurrences": sum(total_occurrences.values()),
        "total_distinct_parser_assertions": len(all_unique_keys),
        "total_experimentally_eligible_assertions": None,
        "experimental_eligibility_reason": "E/F/G eligibility depends on the runner's evidence and pool construction; parser-only replay cannot establish it.",
        "claims_with_explicit_entity_identity": sum(
            item.get("claims_with_explicit_entity_identity", 0) for item in image_items),
        "unresolved_or_ambiguous_dependencies": None,
        "dependency_assessment_status": "not_assessed_without_original_image_grounding",
        "grounding_failures": None,
        "grounding_status": "not_run",
        "parser_failures": sum(item.get("parsing_failures", 0) for item in image_items),
        "per_image": image_items,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["inventory_sha256"] = hashlib.sha256(canonical).hexdigest()
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--condition", default="B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = build_inventory(args.manifest, args.records, args.condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: output[key] for key in (
        "parser_version", "dataset_manifest_images", "images_with_saved_captions_processed",
        "caption_views_processed", "total_parser_accepted_assertion_occurrences",
        "total_distinct_parser_assertions", "total_experimentally_eligible_assertions", "inventory_sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
