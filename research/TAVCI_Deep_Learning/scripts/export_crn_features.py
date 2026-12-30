from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.features import FEATURE_SCHEMA, features_to_array


def main() -> int:
    parser = argparse.ArgumentParser(description="Export checkpoint-independent pre-inspection CRN features from a Standard or Deep Learning TAVCI JSON result.")
    parser.add_argument("--result", required=True, type=Path, help="JSON exported by the Visual Understanding page.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-image-id", help="Prefer a dataset ID; otherwise uses the canonical image SHA-256 in the result.")
    parser.add_argument("--image-family", help="Defaults to source-image ID; set a broader family ID to prevent leakage.")
    parser.add_argument("--image-path", help="Optional relative path to the original image for visual annotation tools.")
    parser.add_argument("--dataset-kind", default="unattested_local_images",
                        help="Use rights_cleared_public_images only for documented public/licensed data.")
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding="utf-8"))
    tavci = result.get("tavci") or {}
    collection = tavci.get("preinspection_feature_collection") or {}
    pool = collection.get("rows") or tavci.get("eligible_target_pool") or []
    if not pool:
        parser.error("result contains no eligible TAVCI claims; enable Standard TAVCI and CRN feature collection first")
    image_id = args.source_image_id
    if not image_id:
        source = result.get("execution_provenance", {}).get("source_fingerprint") or {}
        image_id = source.get("image_sha256") or source.get("pixel_sha256")
    if not image_id:
        image_id = hashlib.sha256(args.result.read_bytes()).hexdigest()
    family = args.image_family or image_id
    rows = []
    for item in pool:
        features = (item.get("features") or item.get("preinspection_crn_features")
                    or item.get("deep_learning_features"))
        if not isinstance(features, dict):
            parser.error("eligible pool is missing pre-inspection CRN feature vectors; enable checkpoint-independent collection")
        features_to_array(features)
        rows.append({"feature_schema": item.get("feature_schema") or item.get("preinspection_feature_schema") or FEATURE_SCHEMA,
                     "source_image_id": str(image_id), "image_family": str(family),
                     "claim_id": str(item.get("claim_id") or item.get("assertion_key")),
                     "assertion_key": item.get("assertion_key"), "features": features,
                     "dataset_kind": args.dataset_kind,
                     "claim_text": item.get("claim") or item.get("claim_text"),
                     "image_path": args.image_path,
                     "legacy_tavci_priority": item.get("legacy_tavci_priority"),
                     "legacy_tavci_priority_components": item.get("legacy_tavci_priority_components", {}),
                     "collection_mode": "checkpoint_independent_standard_tavci" if not tavci.get("deep_learning") else "deep_learning_tavci",
                     "label_source": None})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "rows_appended": len(rows),
                      "source_image_id": image_id, "image_family": family,
                      "dataset_kind": args.dataset_kind,
                      "note": "This file contains pre-inspection features only; labels must be independently reviewed."}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
