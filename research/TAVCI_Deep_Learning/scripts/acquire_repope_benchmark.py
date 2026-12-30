"""Acquire the corrected RePOPE object-existence benchmark into a local image cache."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("research/TAVCI_Deep_Learning/data/phase29/repope"))
    parser.add_argument("--dataset-id", default="MM-Hallu/RePOPE")
    parser.add_argument("--max-rows", type=int, default=0, help="0 acquires the full benchmark")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    try:
        from datasets import DownloadConfig, load_dataset
    except ImportError as exc:
        parser.error("install the optional `datasets` package before acquiring RePOPE: " + str(exc))
    loaded = load_dataset(args.dataset_id, download_mode="reuse_dataset_if_exists",
                          download_config=DownloadConfig(local_files_only=args.local_files_only))
    dataset = loaded["train"] if hasattr(loaded, "keys") and "train" in loaded else (
        loaded[next(iter(loaded.keys()))] if hasattr(loaded, "keys") else loaded)
    limit = min(len(dataset), args.max_rows) if args.max_rows > 0 else len(dataset)
    out = args.output_dir.resolve(); image_dir = out / "images"; image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    image_hashes = {}
    for index in range(limit):
        item = dataset[index]
        image_id = str(item.get("image_id", item.get("coco_image_id", ""))).strip()
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", item.get("label", ""))).strip().casefold()
        if not image_id or not question or answer not in {"yes", "no"}:
            raise ValueError(f"RePOPE row {index} is missing image/question or has a non-binary answer")
        image_value = item.get("image")
        if isinstance(image_value, Image.Image):
            image = image_value.convert("RGB")
        elif isinstance(image_value, dict) and image_value.get("bytes"):
            image = Image.open(io.BytesIO(image_value["bytes"])).convert("RGB")
        elif isinstance(image_value, dict) and image_value.get("path") and Path(image_value["path"]).is_file():
            with Image.open(image_value["path"]) as opened:
                image = opened.convert("RGB")
        else:
            raise ValueError(f"RePOPE row {index} has no decoded image payload")
        filename = f"{image_id}.jpg"
        destination = image_dir / filename
        if not destination.is_file():
            image.save(destination, format="JPEG", quality=95, optimize=True)
        image_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
        image_hashes[image_id] = image_sha
        rows.append({"schema": "tavci-phase29-repope-row-v1", "source_image_id": f"coco:{image_id}",
                     "image_family": f"coco:{image_id}", "coco_image_id": image_id,
                     "image_path": f"images/{filename}", "source_image_sha256": image_sha,
                     "question": question, "answer": answer,
                     "category": str(item.get("category", item.get("pope_split", "unknown"))),
                     "benchmark_id": args.dataset_id, "benchmark_row_index": index})
        if (index + 1) % 500 == 0 or index + 1 == limit:
            progress = {"stage": "acquisition", "rows": index + 1, "requested_rows": limit,
                        "unique_images": len(image_hashes)}
            (out / "acquisition_progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(progress), flush=True)
    manifest = out / "repope_rows.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
                        encoding="utf-8")
    provenance = {"schema": "tavci-phase29-repope-acquisition-v1", "dataset_id": args.dataset_id,
                  "dataset_card_license": "MIT", "benchmark_task": "binary object existence only",
                  "rows": len(rows), "unique_images": len(image_hashes), "image_sha256_by_id": image_hashes,
                  "local_files_only": args.local_files_only,
                  "image_rights_note": "benchmark annotations are MIT; underlying MSCOCO images keep their separate terms",
                  "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "rows": len(rows), "unique_images": len(image_hashes),
                      "provenance": str(out / "provenance.json")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
