"""Compare official-rotation and stored-image object-box alignment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl
from research.TAVCI_Deep_Learning.scripts.measure_enhancement_benefits import measure_objects


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--detector-threshold", type=float, default=0.10)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--model", default="google/owlv2-base-patch16-ensemble")
    args = parser.parse_args()
    source_rows = read_jsonl(args.source_manifest)
    rows = [row for row in source_rows if row.get("official_rotation_degrees") not in (None, 0, 0.0)]
    if not rows:
        parser.error("no non-zero official rotation values in the source manifest")

    from transformers import Owlv2ForObjectDetection, Owlv2Processor

    device = torch.device(args.device)
    processor = Owlv2Processor.from_pretrained(args.model, local_files_only=True)
    model = Owlv2ForObjectDetection.from_pretrained(args.model, local_files_only=True).to(device).eval()
    data_root = args.data_root.resolve()
    output_rows = []
    for index, source in enumerate(rows, 1):
        path = (data_root / source["image_path"]).resolve()
        if data_root not in path.parents or not path.is_file():
            raise ValueError(f"missing or unsafe image path: {source.get('image_path')}")
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        rotation = float(source["official_rotation_degrees"])
        stored_score, stored_counts = measure_objects(
            model, processor, image, source, device, args.detector_threshold)
        corrected_image = image.rotate(rotation, expand=True)
        corrected_score, corrected_counts = measure_objects(
            model, processor, corrected_image, source, device, args.detector_threshold)
        output_rows.append({
            "source_image_id": source["source_image_id"],
            "image_sha256": source["sha256"],
            "official_rotation_degrees_counterclockwise": rotation,
            "stored_size": list(image.size),
            "rotated_size": list(corrected_image.size),
            "stored_orientation_object_f1": stored_score,
            "official_rotation_applied_object_f1": corrected_score,
            "stored_object_counts": stored_counts,
            "rotated_object_counts": corrected_counts,
            "detector_threshold": args.detector_threshold,
        })
        print(json.dumps({"completed": index, "total": len(rows),
                          "source_image_id": source["source_image_id"],
                          "stored_f1": stored_score, "rotated_f1": corrected_score}), flush=True)

    payload = {
        "schema": "tavci-phase29-openimages-orientation-audit-v1",
        "source_manifest": str(args.source_manifest.resolve()),
        "detector_model": args.model,
        "detector_revision": getattr(model.config, "_commit_hash", None),
        "rotation_convention": "PIL positive angle is counterclockwise; official Open Images Rotation value applied",
        "annotation_scope": "positive Open Images box classes only; detector F1 is an alignment diagnostic, not conclusive pixel provenance",
        "rows": output_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
