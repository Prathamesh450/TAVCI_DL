from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import DATASET_SCHEMA, degrade_rgb, split_group
from research.TAVCI_Deep_Learning.models import DEGRADATION_CLASSES


def main() -> int:
    parser = argparse.ArgumentParser(description="Create deterministic DA-CNN degraded-image manifests from local images.")
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-dataset", required=True, help="Dataset name; record its licence separately.")
    parser.add_argument("--coco-instances-json", type=Path, help="Optional COCO instances annotations for later object-F1 measurements.")
    parser.add_argument("--coco-captions-json", type=Path, help="Optional COCO captions for later image-text measurements.")
    parser.add_argument("--image-family-prefix", default="")
    parser.add_argument("--max-images", type=int, default=0, help="0 uses every supported image found.")
    parser.add_argument("--severity-levels", default="0.25,0.5,0.75")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--rights-cleared-confirmed", action="store_true",
                        help="Record the operator's rights/licence confirmation in dataset metadata.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing generated image files.")
    args = parser.parse_args()
    if args.coco_captions_json and not args.coco_instances_json:
        parser.error("COCO captions can only be aligned when --coco-instances-json is also supplied")
    levels = tuple(float(x.strip()) for x in args.severity_levels.split(",") if x.strip())
    if not levels or any(not 0 <= x <= 1 for x in levels):
        parser.error("severity levels must be comma-separated values in [0,1]")
    if not args.images_dir.is_dir():
        parser.error(f"images directory does not exist: {args.images_dir}")
    files = sorted(p for p in args.images_dir.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    if args.max_images > 0:
        files = files[:args.max_images]
    if not files:
        parser.error("no supported images found")
    coco_by_name = {}; categories = {}; refs_by_id = {}; objects_by_id = {}
    if args.coco_instances_json:
        coco = json.loads(args.coco_instances_json.read_text(encoding="utf-8"))
        coco_by_name = {str(row["file_name"]): str(row["id"]) for row in coco.get("images", [])}
        categories = {str(row["id"]): str(row["name"]) for row in coco.get("categories", [])}
        for ann in coco.get("annotations", []):
            objects_by_id.setdefault(str(ann["image_id"]), set()).add(str(ann["category_id"]))
    if args.coco_captions_json:
        caption_data = json.loads(args.coco_captions_json.read_text(encoding="utf-8"))
        for ann in caption_data.get("annotations", []):
            refs_by_id.setdefault(str(ann["image_id"]), []).append(str(ann["caption"]))
    root = args.output_dir.resolve(); image_root = root / "images"; image_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for source in files:
        raw = source.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        source_id = coco_by_name.get(source.name, digest)
        if args.coco_instances_json and source.name not in coco_by_name:
            parser.error(f"image {source.name!r} was not found in the supplied COCO instances file")
        family = (args.image_family_prefix + ":" if args.image_family_prefix else "") + source_id
        split = split_group(family, seed=args.seed)
        with Image.open(source) as opened:
            image = opened.convert("RGB")
        specs = [("clean", 0.0)] + [(kind, level) for kind in DEGRADATION_CLASSES if kind != "clean" for level in levels]
        for kind, severity in specs:
            sample_id = f"{digest[:16]}_{kind}_{int(round(severity * 1000)):03d}"
            relative = Path("images") / f"{sample_id}.png"
            target = root / relative
            if not (args.resume and target.exists()):
                variant, parameters = degrade_rgb(image, kind, severity, seed=args.seed + int(digest[:8], 16) % 100000)
                variant.save(target, format="PNG", optimize=True)
            else:
                _, parameters = degrade_rgb(image, kind, severity, seed=args.seed + int(digest[:8], 16) % 100000)
            rows.append({"schema": DATASET_SCHEMA, "sample_id": sample_id,
                         "source_image_id": source_id, "source_image_sha256": digest,
                         "image_family": family, "source_dataset": args.source_dataset,
                         "object_categories": sorted(objects_by_id.get(source_id, set())),
                         "object_category_names": sorted(categories.get(x, x) for x in objects_by_id.get(source_id, set())),
                         "reference_captions": refs_by_id.get(source_id, []),
                         "split": split, "image_path": relative.as_posix(),
                         "degradation_type": kind, "severity": severity,
                         "generation_parameters": parameters, "enhancement_benefits": {},
                         "benefit_label_source": None})
    manifest = root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    metadata = {"schema": DATASET_SCHEMA, "source_dataset": args.source_dataset,
                "source_image_count": len(files), "sample_count": len(rows),
                "severity_levels": levels, "seed": args.seed,
                "has_coco_instance_annotations": bool(args.coco_instances_json),
                "has_coco_caption_references": bool(args.coco_captions_json),
                "rights_cleared_confirmed_by_operator": bool(args.rights_cleared_confirmed),
                "split_group": "image_family", "split_ratios": {"train": 0.70, "validation": 0.15, "test": 0.15},
                "benefit_labels": "not supplied; attach measured labels before benefit-head research training"}
    (root / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "images": len(files), "samples": len(rows),
                      "split_counts": {s: sum(r["split"] == s for r in rows) for s in ("train", "validation", "test")},
                      "benefit_labels": "missing"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
