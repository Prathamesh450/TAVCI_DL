"""Create grouped Phase 28 DA-CNN inputs from the audited real-image manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import (DATASET_SCHEMA, assert_group_split_disjoint,
                                                degrade_rgb, read_jsonl, split_group)
from research.TAVCI_Deep_Learning.data import severity_parameters
from research.TAVCI_Deep_Learning.models import DEGRADATION_CLASSES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2801)
    parser.add_argument("--severity-levels", default="0.25,0.5,0.75")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source_manifest = args.dataset_manifest.resolve()
    source_root = source_manifest.parent
    source_rows = read_jsonl(source_manifest)
    levels = tuple(float(value.strip()) for value in args.severity_levels.split(",") if value.strip())
    if not source_rows:
        parser.error("source manifest has no rows")
    if not levels or any(not 0 < value <= 1 for value in levels):
        parser.error("severity levels must be in (0,1]")

    out_root = args.output_dir.resolve()
    image_root = out_root / "images"
    image_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    source_lookup: dict[str, dict] = {}
    specs = [("clean", 0.0)] + [(kind, level) for kind in DEGRADATION_CLASSES if kind != "clean"
                                for level in levels]
    for source in source_rows:
        source_id = str(source["source_image_id"])
        family = str(source["image_family"])
        split = split_group(family, seed=args.seed, ratios=(0.60, 0.15, 0.10, 0.15))
        src_path = (source_root / source["image_path"]).resolve()
        if source_root not in src_path.parents:
            raise ValueError(f"unsafe image path for {source_id}")
        with Image.open(src_path) as opened:
            image = opened.convert("RGB")
        source_sha = str(source["sha256"])
        source_lookup[source_id] = source
        seed_base = int(hashlib.sha256(f"{args.seed}:{source_id}".encode()).hexdigest()[:8], 16)
        for kind, severity in specs:
            sample_id = f"{source_sha[:16]}_{kind}_{int(round(severity * 1000)):03d}"
            relative = Path("images") / f"{sample_id}.png"
            destination = out_root / relative
            params = severity_parameters(kind, severity, np.random.default_rng(seed_base))
            if not (args.resume and _is_valid_image(destination)):
                variant, params = degrade_rgb(image, kind, severity, seed=seed_base)
                # These are machine-generated rasters used for training, so a
                # fast lossless PNG avoids JPEG artifact confounding while
                # keeping preprocessing practical across several thousand views.
                temporary = destination.with_name(destination.name + ".part")
                variant.save(temporary, format="PNG", optimize=False, compress_level=1)
                with Image.open(temporary) as check:
                    check.load()
                temporary.replace(destination)
            rows.append({"schema": DATASET_SCHEMA, "sample_id": sample_id,
                         "source_image_id": source_id, "source_image_sha256": source_sha,
                         "image_family": family, "source_dataset": source["dataset"],
                         "split": split, "image_path": relative.as_posix(),
                         "degradation_type": kind, "severity": severity,
                         "generation_parameters": params, "enhancement_benefits": {},
                         "benefit_label_source": None})

    assert_group_split_disjoint(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    keep_images = {row["image_path"] for row in rows}
    for stale in image_root.rglob("*.png"):
        if stale.relative_to(out_root).as_posix() not in keep_images:
            stale.unlink(missing_ok=True)
    counts = {name: sum(row["split"] == name for row in rows)
              for name in ("train", "validation", "calibration", "test")}
    metadata = {"schema": DATASET_SCHEMA, "source_dataset": "Open Images V4 validation with Open Images Localized Narratives validation captions",
                "source_manifest": str(source_manifest), "source_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
                "source_image_count": len(source_rows), "sample_count": len(rows), "severity_levels": levels,
                "seed": args.seed, "split_group": "flickr_image_family",
                "split_ratios": {"train": 0.60, "validation": 0.15, "calibration": 0.10, "test": 0.15},
                "split_counts": counts, "rights_cleared_confirmed_by_operator": all(
                    bool(row.get("source_page_license_verified")) and row.get("license") == "CC BY 2.0"
                    for row in source_rows),
                "rights_basis": "individual source page currently confirmed CC BY 2.0; Open Images annotations/captions retain their separate attribution terms",
                "benefit_labels": "missing until measured from frozen detector and CLIP on each input and four enhanced views",
                "source_metadata_by_id": {key: {"reference_captions": row.get("reference_captions", []),
                    "objects": row.get("objects", []), "source_image_id": key, "sha256": row["sha256"]}
                    for key, row in source_lookup.items()}}
    (out_root / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "source_images": len(source_rows), "samples": len(rows),
                      "split_counts": counts, "group_disjoint": True,
                      "benefit_labels": "not measured"}, indent=2))
    return 0


def _is_valid_image(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


if __name__ == "__main__":
    raise SystemExit(main())
