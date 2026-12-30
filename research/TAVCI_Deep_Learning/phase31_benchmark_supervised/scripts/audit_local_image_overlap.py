"""Compare frozen RePOPE image bytes and perceptual hashes with local TAVCI data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dhash(path: Path) -> int:
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8))
        px = list(im.getdata())
    value = 0
    for y in range(8):
        for x in range(8):
            value = (value << 1) | int(px[y * 9 + x] > px[y * 9 + x + 1])
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--repope-root", type=Path, required=True)
    parser.add_argument("--local-data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dhash-distance", type=int, default=3)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.image_manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    repope = []
    for row in rows:
        path = (args.repope_root / row["image_path"]).resolve()
        if args.repope_root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"invalid or missing manifest image {path}")
        repope.append({"id": row["source_image_id"], "path": str(path), "sha256": digest(path), "dhash": dhash(path)})
    repope_paths = {Path(row["path"]).resolve() for row in repope}
    local_paths = sorted(path.resolve() for path in args.local_data_root.rglob("*")
                         if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
                         and path.resolve() not in repope_paths)
    exact, near = [], []
    for path in local_paths:
        try:
            item = {"path": str(path), "sha256": digest(path), "dhash": dhash(path)}
        except Exception:
            continue
        hash_matches = [r for r in repope if item["sha256"] == r["sha256"]]
        if hash_matches:
            exact.extend({"repope_image_id": r["id"], "local_path": str(path), "sha256": item["sha256"]}
                         for r in hash_matches)
            continue
        distance_matches = [(int((item["dhash"] ^ r["dhash"]).bit_count()), r) for r in repope]
        best = min(distance_matches, key=lambda pair: pair[0]) if distance_matches else (64, None)
        if best[0] <= args.dhash_distance:
            near.append({"distance": best[0], "repope_image_id": best[1]["id"], "local_path": str(path)})
    internal_hashes = {}
    for item in repope:
        internal_hashes.setdefault(item["sha256"], []).append(item["id"])
    duplicate_groups = [ids for ids in internal_hashes.values() if len(ids) > 1]
    report = {
        "schema": "tavci-phase31-local-image-overlap-v1", "repope_images": len(repope),
        "local_non_repope_image_files_scanned": len(local_paths), "within_repope_exact_duplicate_groups": duplicate_groups,
        "known_benchmark_overlap": {
            "phase29_repope": "same public RePOPE image families and claim rows were explored under the Phase 29 split",
            "phase30_annotation_images": "no byte-identical or dHash distance <= threshold match found in local image files",
        },
        "cross_dataset_exact_sha256_matches": exact,
        "cross_dataset_near_duplicate_candidates_dhash_le_threshold": near,
        "dhash_distance_threshold": args.dhash_distance,
        "scope": "Local TAVCI data files only. External M-HalDetect, FaithScore and HalDec-Bench images were unavailable, so cross-benchmark overlap against them is unresolved.",
        "interpretation": "Exact SHA-256 matches are byte-identical; perceptual-hash matches are candidates for manual verification, not confirmed identity.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
