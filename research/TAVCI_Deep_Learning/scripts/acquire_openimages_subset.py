"""Acquire a small, source-audited Open Images validation subset.

Downloads only records with an official CC BY 2.0 metadata entry and a
currently reachable Flickr page that still advertises that same license.
The image bytes come from the Open Images/CVDF S3 mirror documented by the
official Open Images downloader.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "research" / "TAVCI_Deep_Learning" / "data" / "phase28_openimages"
METADATA = DATA / "metadata"
LICENSE_BY = "https://creativecommons.org/licenses/by/2.0/"
IMAGE_ENDPOINT = "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg"
FLICKR_LICENSE_RE = re.compile(r'"license"\s*:\s*"([^\"]+)"')


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_pilot_exclusions(path: Path) -> tuple[set[str], set[str], set[str]]:
    ids: set[str] = set()
    flickr_ids: set[str] = set()
    hashes: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if str(row.get("dataset_id", "")).casefold().startswith("open images"):
            ids.add(str(row.get("source_image_id", "")).casefold())
        family = str(row.get("source_group_id", ""))
        if family.startswith("flickr:"):
            flickr_ids.add(family.split(":", 1)[1])
        if row.get("sha256"):
            hashes.add(str(row["sha256"]).casefold())
    return ids, flickr_ids, hashes


def photo_id(landing_url: str) -> str | None:
    match = re.search(r"/photos/[^/]+/(\d+)", landing_url)
    return match.group(1) if match else None


def diversity_tags(categories: list[str], captions: list[str], *, box_count: int,
                   distinct_classes: int) -> list[str]:
    text = " ".join([*categories, *captions]).casefold()
    tags = []
    if any(term in text for term in ("indoor", "interior", "room", "kitchen", "bedroom", "bathroom",
                                    "living room", "furniture", "chair", "table", "sofa", "couch", "bed",
                                    "cabinet", "refrigerator", "microwave", "sink", "toilet", "lamp", "curtain")):
        tags.append("indoor")
    if any(term in text for term in ("outdoor", "street", "road", "tree", "grass", "sky", "mountain",
                                    "river", "lake", "beach", "landscape", "sidewalk", "forest", "park")):
        tags.append("outdoor")
    if any(term in text for term in ("person", "people", "man", "woman", "child", "boy", "girl", "human")):
        tags.append("people")
    if any(term in text for term in ("animal", "mammal", "bird", "dog", "cat", "horse", "cow", "sheep",
                                    "elephant", "bear", "fish", "insect", "tiger", "zebra", "giraffe", "monkey")):
        tags.append("animal")
    if box_count >= 7 or distinct_classes >= 5:
        tags.append("complex_multi_object")
    return tags


def verify_source_page(row: dict) -> tuple[bool, str]:
    url = row.get("OriginalLandingURL", "")
    if "flickr.com/photos/" not in url:
        return False, "not_a_flickr_photo_page"
    request = Request(url, headers={"User-Agent": "Mozilla/5.0 TAVCI-research-dataset-acquisition/1.0"})
    try:
        with urlopen(request, timeout=18) as response:
            if response.status != 200:
                return False, f"http_{response.status}"
            body = response.read(700_000).decode("utf-8", "replace")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        return False, f"source_page_error:{type(exc).__name__}"
    license_values = {value.rstrip("/") for value in FLICKR_LICENSE_RE.findall(body)}
    if LICENSE_BY.rstrip("/") not in license_values:
        return False, "current_source_page_does_not_confirm_cc_by_2_0"
    return True, "current_flickr_page_confirms_cc_by_2_0"


def load_candidates(*, sample_seed: int, pilot_manifest: Path) -> tuple[list[dict], dict]:
    meta_path = METADATA / "validation-images-with-rotation.csv"
    boxes_path = METADATA / "validation-annotations-bbox.csv"
    captions_path = METADATA / "open_images_validation_captions.jsonl"
    descriptions_path = METADATA / "class-descriptions-boxable.csv"
    required = (meta_path, boxes_path, captions_path, descriptions_path)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("download official metadata first: " + ", ".join(missing))
    metadata = {row["ImageID"].casefold(): row for row in csv.DictReader(meta_path.open(encoding="utf-8-sig"))}
    captions: dict[str, list[dict]] = {}
    for line in captions_path.open(encoding="utf-8"):
        row = json.loads(line)
        captions.setdefault(str(row["image_id"]).casefold(), []).append(row)
    categories = {}
    with descriptions_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if len(row) >= 2:
                categories[row[0]] = row[1]
    boxes: dict[str, list[dict]] = {}
    with boxes_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            boxes.setdefault(row["ImageID"].casefold(), []).append(row)
    pilot_ids, pilot_flickr, pilot_hashes = read_pilot_exclusions(pilot_manifest)
    candidates = []
    for image_id, row in metadata.items():
        flickr_id = photo_id(row.get("OriginalLandingURL", ""))
        if row.get("License", "").rstrip("/") != LICENSE_BY.rstrip("/"):
            continue
        if image_id in pilot_ids or (flickr_id and flickr_id in pilot_flickr):
            continue
        if image_id not in captions or image_id not in boxes or not row.get("OriginalMD5"):
            continue
        image_boxes = [box for box in boxes[image_id] if box.get("IsGroupOf") != "1"]
        distinct_classes = {box["LabelName"] for box in image_boxes}
        if len(distinct_classes) < 2:
            continue
        refs = [str(item.get("caption", "")).strip() for item in captions[image_id]
                if str(item.get("caption", "")).strip()]
        if not refs:
            continue
        row_seed = int(hashlib.sha256(f"{sample_seed}:{image_id}".encode()).hexdigest()[:16], 16)
        category_names = sorted({categories.get(box["LabelName"], box["LabelName"]) for box in image_boxes})
        candidates.append({"image_id": image_id, "source": row, "flickr_id": flickr_id,
                           "captions": refs, "boxes": image_boxes,
                           "class_names": categories,
                           "category_names": category_names,
                           "distinct_classes": len(distinct_classes),
                           "scene_tags": diversity_tags(category_names, refs, box_count=len(image_boxes),
                                                         distinct_classes=len(distinct_classes)),
                           "stable_order": row_seed})
    candidates.sort(key=lambda item: item["stable_order"])
    return candidates, {"pilot_openimages_ids_excluded": len(pilot_ids),
                        "pilot_flickr_families_excluded": len(pilot_flickr),
                        "pilot_binary_hashes_to_exclude": sorted(pilot_hashes),
                        "candidate_count_after_metadata_filter": len(candidates)}


def fetch_image(candidate: dict, destination: Path, timeout: int = 30) -> dict:
    image_id = candidate["image_id"]
    url = IMAGE_ENDPOINT.format(split="validation", image_id=image_id)
    request = Request(url, headers={"User-Agent": "TAVCI-Phase28/1.0 dataset-research"})
    last_error = "download_failed"
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                if response.status != 200:
                    raise OSError(f"http_{response.status}")
                payload = response.read()
            temp = destination.with_suffix(".jpg.part")
            temp.write_bytes(payload)
            with Image.open(temp) as image:
                image.verify()
            temp.replace(destination)
            digest = hashlib.sha256(payload).hexdigest()
            original_md5 = base64.b64decode(candidate["source"]["OriginalMD5"])
            mirror_md5 = hashlib.md5(payload).digest()
            with Image.open(destination) as image:
                width, height = image.size
            return {"ok": True, "image_id": image_id, "path": destination,
                    "sha256": digest, "mirror_md5_matches_original_metadata": mirror_md5 == original_md5,
                    "width": width, "height": height, "bytes": len(payload)}
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = f"{type(exc).__name__}:{exc}"
            time.sleep(0.25 * (attempt + 1))
    return {"ok": False, "image_id": image_id, "error": last_error}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-images", type=int, default=250)
    parser.add_argument("--sample-seed", type=int, default=2801)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pilot-manifest", type=Path, default=ROOT / "research" / "TAVCI_PILOT_DATASET_MANIFEST.jsonl")
    parser.add_argument("--candidate-window", type=int, default=900,
                        help="Number of deterministic metadata candidates screened for current per-image rights and availability.")
    args = parser.parse_args()
    if args.target_images < 20 or args.target_images > 300:
        parser.error("target image count must be in [20,300]")
    DATA.mkdir(parents=True, exist_ok=True)
    images_dir = DATA / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    candidates, exclusions = load_candidates(sample_seed=args.sample_seed, pilot_manifest=args.pilot_manifest)
    window = candidates[:max(args.candidate_window, args.target_images)]
    print(f"metadata candidates={len(candidates)}; checking {len(window)} current source pages", flush=True)
    verified = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(verify_source_page, item["source"]): item for item in window}
        for n, future in enumerate(as_completed(futures), 1):
            item = futures[future]
            try:
                ok, reason = future.result()
            except Exception as exc:
                ok, reason = False, f"page_check_error:{type(exc).__name__}"
            item["page_verified"] = bool(ok)
            item["page_verification_status"] = reason
            if ok:
                verified.append(item)
            if n % 50 == 0:
                print(f"source pages checked={n}/{len(window)}; license-confirmed={len(verified)}", flush=True)
    # Balance coarse scene/object-family strata where the verified candidate
    # pool allows, then fill from the stable random-like order. These sampling
    # tags are strata, not exhaustive scene labels or truth annotations.
    unique = []
    seen_families = set()
    ordered = sorted(verified, key=lambda value: value["stable_order"])
    selected_ids = set()
    for tag, quota in (("indoor", 45), ("animal", 45), ("people", 85),
                       ("outdoor", 65), ("complex_multi_object", 80)):
        tag_count = sum(tag in item["scene_tags"] for item in unique)
        for item in ordered:
            if tag_count >= quota or len(unique) >= args.target_images:
                break
            family = item["flickr_id"] or item["image_id"]
            if tag in item["scene_tags"] and item["image_id"] not in selected_ids and family not in seen_families:
                unique.append(item)
                selected_ids.add(item["image_id"])
                seen_families.add(family)
                tag_count += 1
    for item in ordered:
        if len(unique) >= args.target_images:
            break
        family = item["flickr_id"] or item["image_id"]
        if item["image_id"] not in selected_ids and family not in seen_families:
            unique.append(item)
            selected_ids.add(item["image_id"])
            seen_families.add(family)
    if len(unique) < args.target_images:
        raise RuntimeError(f"Only {len(unique)} records passed current source-page license checks; increase --candidate-window.")
    pilot_hashes = set(exclusions.pop("pilot_binary_hashes_to_exclude"))
    out_rows = []
    failures = []
    for start in range(0, len(unique), args.workers):
        if len(out_rows) >= args.target_images:
            break
        batch = unique[start:start + args.workers]
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(lambda item: fetch_image(item, images_dir / f"{item['image_id']}.jpg"), batch))
        for item, result in zip(batch, results):
            if not result["ok"]:
                failures.append({"image_id": item["image_id"], "reason": result["error"]})
                continue
            if len(out_rows) >= args.target_images:
                Path(result["path"]).unlink(missing_ok=True)
                continue
            if result["sha256"] in pilot_hashes:
                (images_dir / f"{item['image_id']}.jpg").unlink(missing_ok=True)
                failures.append({"image_id": item["image_id"], "reason": "binary_duplicate_of_frozen_pilot"})
                continue
            source = item["source"]
            boxes = []
            for box in item["boxes"]:
                if box.get("IsGroupOf") == "1":
                    continue
                boxes.append({"label_id": box["LabelName"],
                    "label": item["class_names"].get(box["LabelName"], box["LabelName"]),
                    "bbox_xyxy_normalized": [float(box["XMin"]), float(box["YMin"]),
                                             float(box["XMax"]), float(box["YMax"])],
                    "occluded": box.get("IsOccluded") == "1",
                    "truncated": box.get("IsTruncated") == "1"})
            out_rows.append({"dataset": "Open Images V4 validation with Open Images Localized Narratives validation captions",
                "source_image_id": item["image_id"], "image_family": f"flickr:{item['flickr_id']}",
                "split_source": "official_validation_internally_group_split_before_training",
                "image_path": f"images/{item['image_id']}.jpg", "sha256": result["sha256"],
                "pixel_sha256": _pixel_sha256(result["path"]),
                "width": result["width"], "height": result["height"], "file_bytes": result["bytes"],
                "official_original_url": source["OriginalURL"],
                "official_source_page": source["OriginalLandingURL"],
                "official_original_size_bytes": int(source.get("OriginalSize") or 0),
                "official_rotation_degrees": _optional_float(source.get("Rotation")),
                "source_page_license_verified": True,
                "source_page_license_checked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "license": "CC BY 2.0",
                "license_url": LICENSE_BY, "author": source.get("Author", ""),
                "author_profile_url": source.get("AuthorProfileURL", ""),
                "title": source.get("Title", ""), "official_metadata_original_md5_base64": source["OriginalMD5"],
                "mirror_md5_matches_original_metadata": result["mirror_md5_matches_original_metadata"],
                "official_image_mirror_url": IMAGE_ENDPOINT.format(split="validation", image_id=item["image_id"]),
                "sampling_scene_tags": item["scene_tags"],
                "reference_captions": item["captions"], "object_annotations_complete_for_positive_classes": True,
                "object_annotations_caveat": "Open Images validation boxes are complete for positively human-verified classes; unlabelled classes are not negative truth.",
                "objects": boxes})
            if len(out_rows) % 25 == 0:
                print(f"verified image bytes={len(out_rows)}/{args.target_images}", flush=True)
    if len(out_rows) != args.target_images:
        raise RuntimeError(f"Downloaded {len(out_rows)}/{args.target_images} selected images; retries exhausted after {len(unique)} verified candidates. Recent failures: {failures[-12:]}")
    out_rows.sort(key=lambda row: row["source_image_id"])
    keep_paths = {Path(row["image_path"]).name for row in out_rows}
    for leftover in images_dir.glob("*.jpg"):
        if leftover.name not in keep_paths:
            leftover.unlink(missing_ok=True)
    manifest = DATA / "dataset_manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in out_rows),
                        encoding="utf-8")
    inventory = {"dataset": "Open Images V4 validation subset with Open Images Localized Narratives validation captions",
        "source_urls": [
            "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
            "https://storage.googleapis.com/openimages/2018_04/validation/validation-annotations-bbox.csv",
            "https://storage.googleapis.com/openimages/2018_04/class-descriptions-boxable.csv",
            "https://storage.googleapis.com/localized-narratives/annotations/open_images_validation_captions.jsonl",
            "https://github.com/openimages/dataset/blob/main/downloader.py"],
        "dataset_license": "Open Images annotations: CC BY 4.0; individual selected photos: current source pages checked for CC BY 2.0.",
        "dataset_license_caveat": "Open Images says it makes no warranty about each image’s license; current individual Flickr source-page license was checked before inclusion.",
        "source_image_count": len(out_rows), "target_source_image_count": args.target_images,
        "heldout_split_policy": "stable SHA-256 grouped split on Flickr image family, 60/15/10/15 train/validation/calibration/test; assigned by preparation script before training",
        "pilot_exclusions": exclusions, "sample_seed": args.sample_seed,
        "source_page_license_verified_count": sum(row["source_page_license_verified"] for row in out_rows),
        "official_rotation_counts": {str(value): sum(row["official_rotation_degrees"] == value for row in out_rows)
                                      for value in sorted({row["official_rotation_degrees"] for row in out_rows},
                                                          key=lambda item: (item is None, item or 0))},
        "unique_source_families": len({row["image_family"] for row in out_rows}),
        "sampling_strata_counts": {tag: sum(tag in row.get("sampling_scene_tags", []) for row in out_rows)
                                   for tag in ("indoor", "outdoor", "people", "animal", "complex_multi_object")},
        "pilot_binary_sha256_exclusion_check": "all downloaded files checked against the frozen 24-image pilot; no match",
        "image_bytes_mirror_md5_match_count": sum(row["mirror_md5_matches_original_metadata"] for row in out_rows),
        "official_original_size_exact_byte_match_count": sum(
            row["official_original_size_bytes"] == row["file_bytes"] for row in out_rows),
        "mirror_content_note": "CVDF mirror byte size and MD5 can differ from OriginalURL metadata; SHA-256/pixel SHA-256 identify bytes used.",
        "failed_candidates": failures, "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (DATA / "dataset_inventory.json").write_text(json.dumps(inventory, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(manifest), "inventory": inventory}, indent=2, ensure_ascii=False))
    return 0


def _pixel_sha256(path: Path) -> str:
    with Image.open(path) as image:
        pixels = image.convert("RGB").tobytes()
    return hashlib.sha256(pixels).hexdigest()


def _optional_float(value: str | None) -> float | None:
    if value is None or not value.strip() or value.strip().casefold() == "nan":
        return None
    result = float(value)
    return result if result == result else None


if __name__ == "__main__":
    raise SystemExit(main())
