"""Freeze an image-family-disjoint M-HalDetect segment manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


LABELS = {"ACCURATE": 0, "INACCURATE": 1}
ALL_LABELS = {"ACCURATE", "INACCURATE", "UNSURE", "ANALYSIS"}
TARGET_SPLITS = {"train": 180, "validation": 45, "calibration": 30, "test": 45}


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows_for(repo: Path) -> tuple[list[dict], dict[str, str]]:
    output, split_by_file = [], {}
    for file_name in ("train_raw.json", "val_raw.json"):
        path = repo / file_name
        split_by_file[file_name] = file_sha(path)
        source = json.loads(path.read_text(encoding="utf-8"))
        for image_row_index, record in enumerate(source):
            image_name = Path(record["image"]).name
            image_id = Path(image_name).stem.rsplit("_", 1)[-1]
            if not image_id.isdigit():
                raise ValueError(f"unexpected M-HalDetect image name: {image_name}")
            image_id = str(int(image_id))
            response = str(record["response"])
            for segment_index, annotation in enumerate(record["annotations"]):
                label = str(annotation["label"])
                if label not in ALL_LABELS:
                    raise ValueError(f"unknown M-HalDetect segment label: {label}")
                start, end = int(annotation["start"]), int(annotation["end"])
                text = str(annotation["text"])
                if start < 0 or end > len(response) or response[start:end] != text:
                    raise ValueError(f"span mismatch at {file_name}:{image_row_index}:{segment_index}")
                record_id = hashlib.sha256(
                    f"{file_name}|{image_row_index}|{image_id}|{start}|{end}|{label}".encode()).hexdigest()[:24]
                output.append({
                    "schema": "tavci-phase31-mhal-segment-v1", "record_id": record_id,
                    "source_dataset": "hendryx-scale/mhal-detect", "source_file": file_name,
                    "source_image_id": image_id, "image_family": f"coco2014:{image_id}",
                    "image_name": image_name, "source_row_index": image_row_index,
                    "question": str(record["question"]), "response": response,
                    "response_generator": "InstructBLIP per M-HalDetect paper",
                    "prompt_provenance": "human-curated prompts per M-HalDetect paper",
                    "segment_index": segment_index, "segment_start": start, "segment_end": end,
                    "segment_text": text, "benchmark_label": label,
                    "label": LABELS.get(label), "label_source": "mhal_benchmark_human_span_annotation",
                    "feature_label_excluded": True,
                })
    return output, split_by_file


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--repope-image-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=31031)
    parser.add_argument("--families", type=int, default=300)
    args = parser.parse_args()
    if sum(TARGET_SPLITS.values()) != args.families:
        parser.error("the requested family count must equal the fixed 180/45/30/45 group allocation")
    rows, source_hashes = rows_for(args.repo)
    source_ids = {row["source_image_id"] for row in rows}
    repope = {str(int(str(json.loads(line)["source_image_id"]).split(":")[-1]))
              for line in args.repope_image_manifest.read_text(encoding="utf-8").splitlines() if line.strip()}
    overlap = source_ids & repope
    eligible = sorted(source_ids - overlap,
                      key=lambda x: hashlib.sha256(f"phase31-mhal:{args.seed}:{x}".encode()).hexdigest())
    if len(eligible) < args.families:
        parser.error(f"only {len(eligible)} non-overlapping M-HalDetect image families remain")
    selected = eligible[:args.families]
    rng = random.Random(args.seed)
    rng.shuffle(selected)
    assignment, offset = {}, 0
    for split, count in TARGET_SPLITS.items():
        assignment.update({image_id: split for image_id in selected[offset:offset + count]})
        offset += count
    output = [row for row in rows if row["source_image_id"] in assignment]
    for row in output:
        row["split"] = assignment[row["source_image_id"]]
        row["original_release_partition"] = row["source_file"]
    output.sort(key=lambda r: (r["split"], r["image_family"], r["source_row_index"], r["segment_index"]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output), encoding="utf-8")
    image_rows = [{"source_image_id": image_id,
                   "image_family": f"coco2014:{image_id}",
                   "image_name": f"COCO_val2014_{int(image_id):012d}.jpg",
                   "image_url": f"https://images.cocodataset.org/val2014/COCO_val2014_{int(image_id):012d}.jpg",
                   "split": assignment[image_id], "dataset": "MSCOCO 2014 validation; image rights remain with source creators"}
                  for image_id in sorted(selected, key=int)]
    args.image_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.image_manifest.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in image_rows), encoding="utf-8")
    counts = {}
    for split in TARGET_SPLITS:
        part = [row for row in output if row["split"] == split]
        labels = Counter(row["benchmark_label"] for row in part)
        counts[split] = {"families": len({r["image_family"] for r in part}), "segments_all_labels": len(part),
                         "accurate_usable": labels["ACCURATE"], "inaccurate_usable": labels["INACCURATE"],
                         "analysis_excluded": labels["ANALYSIS"], "unsure_excluded": labels["UNSURE"],
                         "binary_usable": labels["ACCURATE"] + labels["INACCURATE"]}
    test_errors = counts["test"]["inaccurate_usable"]
    if sum(value["binary_usable"] for value in counts.values()) < 2000 or test_errors < 100:
        parser.error(f"selection does not meet exploratory minimum: usable={sum(v['binary_usable'] for v in counts.values())}, test incorrect={test_errors}")
    digest = file_sha(args.output)
    report = {
        "schema": "tavci-phase31-mhal-frozen-split-v1", "dataset": "M-HalDetect",
        "seed": args.seed, "families": len(selected), "group_key": "COCO 2014 image id",
        "family_split": TARGET_SPLITS, "group_disjoint": True,
        "excluded_image_families_overlapping_repope": len(overlap),
        "source_train_val_image_overlap": 27,
        "source_split_policy": "original train_raw/val_raw split is not used as-is because 27 image families overlap; rows are reassigned by image family",
        "selected_manifest_rows": len(output), "split_counts": counts,
        "binary_training_labels": "ACCURATE=0, INACCURATE=1; ANALYSIS and UNSURE retained in manifest but excluded from binary classification",
        "unit": "annotated response span segment; not an atomic fact unless independently mapped",
        "span_offset_audit": "all source spans were checked against response[start:end]; zero mismatches",
        "label_source": "benchmark human annotations; prompts curated by humans and responses generated by InstructBLIP per paper",
        "source_repository_commit": "6ef75f547c81a65dbb4883624a4bc34321c43b9c",
        "source_file_sha256": source_hashes,
        "manifest": str(args.output), "manifest_sha256": digest,
        "image_manifest": str(args.image_manifest), "image_manifest_rows": len(image_rows),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": [
            "M-HalDetect segment labels are span-level human annotations and are not merged with RePOPE object-question labels.",
            "Analysis and unsure labels are preserved and excluded from binary training/evaluation.",
            "Selected 300-family subset is deterministic and not the full 3,454-image released set.",
            "40 image IDs shared with the local RePOPE families are excluded from this M-HalDetect subset.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
