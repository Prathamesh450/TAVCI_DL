"""Extract and freeze an image-disjoint M-HalDetect subset from cached HF Parquet shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO


LABELS = {"ACCURATE": 0, "INACCURATE": 1}
SPLITS = {"train": 150, "validation": 40, "calibration": 20, "test": 40}


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def row_key(question: str, response: str) -> str:
    return hashlib.sha256((question + "\0" + response).encode("utf-8")).hexdigest()


def repository_commit(path: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={path.resolve()}", "-C", str(path), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, timeout=10,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-repo", type=Path, required=True)
    parser.add_argument("--hf-mirror", type=Path, required=True)
    parser.add_argument("--repope-image-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31032)
    args = parser.parse_args()
    if sum(SPLITS.values()) != 250:
        raise ValueError("the frozen allocation is expected to use exactly 250 families")
    source_path = args.raw_repo / "train_raw.json"
    raw = json.loads(source_path.read_text(encoding="utf-8"))
    fingerprint_to_id: dict[str, str] = {}
    records_by_id: dict[str, list[dict]] = {}
    for row in raw:
        image_id = str(int(Path(row["image"]).stem.rsplit("_", 1)[-1]))
        fingerprint = row_key(str(row["question"]), str(row["response"]))
        previous = fingerprint_to_id.get(fingerprint)
        if previous is not None and previous != image_id:
            raise ValueError("ambiguous response fingerprint maps to multiple images")
        fingerprint_to_id[fingerprint] = image_id
        records_by_id.setdefault(image_id, []).append(row)

    parquet_files = sorted(args.hf_mirror.glob("train-*.parquet"))
    if not parquet_files:
        parser.error("no downloaded HF M-HalDetect parquet shards were found")
    available: set[str] = set()
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=128, columns=["question", "response"]):
            for question, response in zip(batch.column("question").to_pylist(), batch.column("response").to_pylist()):
                image_id = fingerprint_to_id.get(row_key(str(question), str(response)))
                if image_id is not None:
                    available.add(image_id)
    repope_ids = {str(int(str(json.loads(line)["source_image_id"]).split(":")[-1]))
                  for line in args.repope_image_manifest.read_text(encoding="utf-8").splitlines() if line.strip()}
    candidates = sorted(available - repope_ids,
                        key=lambda value: hashlib.sha256(f"phase31-mhal-embedded:{args.seed}:{value}".encode()).hexdigest())
    if len(candidates) < 250:
        parser.error(f"only {len(candidates)} non-overlapping image families have cached image bytes")
    chosen = candidates[:250]
    random.Random(args.seed).shuffle(chosen)
    assignment, offset = {}, 0
    for split, count in SPLITS.items():
        assignment.update({image_id: split for image_id in chosen[offset:offset + count]})
        offset += count

    args.output_root.mkdir(parents=True, exist_ok=True)
    image_dir = args.output_root / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    saved: dict[str, dict] = {}
    for path in parquet_files:
        pf = pq.ParquetFile(path)
        columns = ["question", "response", "image"]
        for batch in pf.iter_batches(batch_size=32, columns=columns):
            questions = batch.column("question").to_pylist()
            responses = batch.column("response").to_pylist()
            images = batch.column("image").to_pylist()
            for question, response, image in zip(questions, responses, images):
                image_id = fingerprint_to_id.get(row_key(str(question), str(response)))
                if image_id not in assignment:
                    continue
                if not image or not image.get("bytes"):
                    raise ValueError(f"selected image {image_id} has no embedded bytes")
                payload = image["bytes"]
                image_hash = sha_bytes(payload)
                target = image_dir / f"COCO_val2014_{int(image_id):012d}.jpg"
                previous = saved.get(image_id)
                if previous is not None:
                    if previous["sha256"] != image_hash:
                        raise ValueError(f"conflicting embedded image bytes for COCO id {image_id}")
                    continue
                with Image.open(BytesIO(payload)) as check:
                    check.verify()
                target.write_bytes(payload)
                saved[image_id] = {"source_image_id": image_id, "image_family": f"coco2014:{image_id}",
                                   "image_name": target.name, "image_path": str(target),
                                   "sha256": image_hash, "split": assignment[image_id],
                                   "source": "MM-Hallu official Hugging Face Parquet image column",
                                   "source_shard": path.name}
        if len(saved) == 250:
            break
    if set(saved) != set(assignment):
        raise ValueError(f"selected image extraction incomplete: {len(saved)}/250")

    manifest_rows = []
    for image_id in chosen:
        split = assignment[image_id]
        for source in records_by_id[image_id]:
            response = str(source["response"])
            source_file = "train_raw.json"
            for index, annotation in enumerate(source["annotations"]):
                label = str(annotation["label"])
                start, end = int(annotation["start"]), int(annotation["end"])
                segment = str(annotation["text"])
                if response[start:end] != segment:
                    raise ValueError(f"span mismatch at COCO image {image_id}")
                manifest_rows.append({
                    "schema": "tavci-phase31-mhal-segment-image-v1",
                    "record_id": hashlib.sha256(f"{image_id}|{source_file}|{source['question']}|{source['response']}|{start}|{end}|{label}".encode()).hexdigest()[:24],
                    "source_dataset": "M-HalDetect", "source_image_id": image_id,
                    "image_family": f"coco2014:{image_id}", "image_path": saved[image_id]["image_path"],
                    "source_image_sha256": saved[image_id]["sha256"], "source_file": source_file,
                    "question": str(source["question"]), "response": response,
                    "response_generator": "InstructBLIP", "segment_index": index,
                    "segment_start": start, "segment_end": end, "segment_text": segment,
                    "benchmark_label": label, "label": LABELS.get(label),
                    "label_source": "mhal_benchmark_human_span_annotation", "split": split,
                })
    manifest_rows.sort(key=lambda r: (r["split"], r["image_family"], r["response"], r["segment_index"]))
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in manifest_rows), encoding="utf-8")
    image_rows = [saved[image_id] for image_id in sorted(saved, key=int)]
    args.image_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.image_manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in image_rows), encoding="utf-8")
    counts = {}
    for split in SPLITS:
        part = [row for row in manifest_rows if row["split"] == split]
        labels = Counter(row["benchmark_label"] for row in part)
        counts[split] = {"families": len({r["image_family"] for r in part}), "spans": len(part),
                         "accurate_usable": labels["ACCURATE"], "inaccurate_usable": labels["INACCURATE"],
                         "analysis_excluded": labels["ANALYSIS"], "unsure_excluded": labels["UNSURE"],
                         "binary_usable": labels["ACCURATE"] + labels["INACCURATE"]}
    usable = sum(v["binary_usable"] for v in counts.values())
    if usable < 2000 or counts["test"]["inaccurate_usable"] < 100:
        parser.error(f"subset did not meet target: usable={usable}; test incorrect={counts['test']['inaccurate_usable']}")
    report = {
        "schema": "tavci-phase31-mhal-embedded-image-split-v1", "dataset": "M-HalDetect",
        "seed": args.seed, "families": 250, "family_split": SPLITS, "group_disjoint": True,
        "source_partitions": "source train_raw.json only; image-family groups reassigned 150/40/20/40",
        "excluded_repope_image_families": len(available & repope_ids),
        "available_local_train_shard_families": len(available), "selected_family_ids": sorted(chosen, key=int),
        "label_counts": counts, "binary_usable_segments": usable,
        "unit": "human-annotated response segment; kept separate from atomic facts and RePOPE questions",
        "label_mapping": "ACCURATE=0, INACCURATE=1; ANALYSIS and UNSURE preserved and excluded from binary training/evaluation",
        "span_offset_audit": "all selected source spans matched response character offsets exactly",
        "image_assets": "embedded bytes extracted from local official Hugging Face M-HalDetect Parquet shards; images are not redistributed in the final ZIP",
        "image_files": len(image_rows), "manifest_rows": len(manifest_rows),
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "image_manifest_sha256": hashlib.sha256(args.image_manifest.read_bytes()).hexdigest(),
        "source_repository_commit": "6ef75f547c81a65dbb4883624a4bc34321c43b9c",
        "hf_mirror_commit": repository_commit(args.hf_mirror),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": ["Subset rows come from the M-HalDetect source train partition; the source validation images were not present in the locally downloaded Parquet shards.",
                        "The official HF mirror checkout was incomplete because later LFS downloads failed when DNS access was unavailable; selected images were fully extracted and verified from completed shards."],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
