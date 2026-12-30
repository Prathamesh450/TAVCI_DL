"""Measure object-F1 and CLIP changes with fixed local evidence models.

Each JSONL row is a single source-image/view measurement. Existing rows are
resumed by source SHA-256 and view, so interrupted runs do not redo inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EnhancementParams
from research.TAVCI_Deep_Learning.data import read_jsonl
from src.image_enhancement import apply_enhancements, pil_to_rgb_array


def box_iou(left: list[float], right: list[float]) -> float:
    x1, y1 = max(left[0], right[0]), max(left[1], right[1])
    x2, y2 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_l = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    area_r = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    return intersection / max(area_l + area_r - intersection, 1e-9)


def measure_objects(model, processor, image: Image.Image, source: dict, device: torch.device,
                    threshold: float) -> tuple[float, dict]:
    positives: dict[str, list[list[float]]] = {}
    names: dict[str, str] = {}
    width, height = image.size
    for item in source.get("objects", []):
        positives.setdefault(str(item["label_id"]), []).append(
            [float(v) * (width if i % 2 == 0 else height)
             for i, v in enumerate(item["bbox_xyxy_normalized"])])
        names[str(item["label_id"])] = str(item["label"])
    queries = [names[key] for key in positives]
    if not queries:
        raise ValueError("source image has no positive object boxes")
    inputs = processor(text=queries, images=image, return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model(**inputs)
    target_sizes = torch.tensor([[height, width]], device=device)
    result = processor.post_process_grounded_object_detection(
        output, target_sizes=target_sizes, threshold=threshold, text_labels=[queries])[0]
    predicted: dict[str, list[list[float]]] = {}
    for label_idx, box in zip(result["labels"].cpu().tolist(), result["boxes"].cpu().tolist()):
        if 0 <= int(label_idx) < len(queries):
            label_id = list(positives)[int(label_idx)]
            predicted.setdefault(label_id, []).append([float(v) for v in box])
    tp = fp = fn = 0
    for label_id, truth_boxes in positives.items():
        candidates = sorted(((box_iou(pred, truth), i, j)
                             for i, pred in enumerate(predicted.get(label_id, []))
                             for j, truth in enumerate(truth_boxes)), reverse=True)
        matched_pred: set[int] = set(); matched_truth: set[int] = set()
        for overlap, i, j in candidates:
            if overlap < 0.5:
                break
            if i not in matched_pred and j not in matched_truth:
                matched_pred.add(i); matched_truth.add(j)
        tp += len(matched_pred); fn += len(truth_boxes) - len(matched_truth)
        fp += len(predicted.get(label_id, [])) - len(matched_pred)
    score = (2 * tp) / max(2 * tp + fp + fn, 1)
    return float(score), {"tp": tp, "fp": fp, "fn": fn, "iou_threshold": 0.5,
                          "detector_threshold": threshold, "positive_classes": len(positives),
                          "class_names": queries}


def measure_clip(model, processor, image: Image.Image, captions: list[str], device: torch.device) -> float:
    if not captions:
        raise ValueError("source image has no localized narrative references")
    inputs = processor(text=captions, images=image, return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model(**inputs)
        image_features = output.image_embeds / output.image_embeds.norm(dim=-1, keepdim=True)
        text_features = output.text_embeds / output.text_embeds.norm(dim=-1, keepdim=True)
        cosine = (text_features @ image_features[0]).float()
    return float(((cosine.mean().item() + 1.0) / 2.0))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True,
                        help="Audited real-image manifest containing positive boxes and Localized Narratives.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=0, help="0 measures all source images")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--detector-threshold", type=float, default=0.10)
    parser.add_argument("--owl-model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--allow-model-download", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor

    device = torch.device(args.device)
    local_only = not args.allow_model_download
    print(f"loading frozen evidence models (local_files_only={local_only})", flush=True)
    owl_processor = Owlv2Processor.from_pretrained(args.owl_model, local_files_only=local_only)
    owl = Owlv2ForObjectDetection.from_pretrained(args.owl_model, local_files_only=local_only).to(device).eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=local_only)
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=local_only).to(device).eval()

    sample_rows = read_jsonl(args.dataset_manifest)
    source_rows = read_jsonl(args.source_manifest)
    sources_by_id = {str(row["source_image_id"]): row for row in source_rows}
    if args.max_images > 0:
        sample_rows = sorted(sample_rows, key=lambda row: hashlib.sha256(
            f"phase28-measure:{row['sample_id']}".encode()).hexdigest())[:args.max_images]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed: set[tuple[str, str]] = set()
    if args.output.is_file():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                old = json.loads(line)
                completed.add((str(old["sample_id"]), str(old["view"])))
    root = args.data_root.resolve()
    params = EnhancementParams()
    views = {"input": None, "denoising": "denoised", "sharpening": "sharpened",
             "brightness_contrast": "brightness_contrast", "gamma": "gamma"}
    started = time.time()
    for index, sample in enumerate(sample_rows, 1):
        source = sources_by_id[str(sample["source_image_id"])]
        image_path = (root / sample["image_path"]).resolve()
        if root not in image_path.parents:
            raise ValueError("image path escapes the real dataset root")
        with Image.open(image_path) as opened:
            original = opened.convert("RGB")
        variants = {"input": original}
        enhancements = apply_enhancements(pil_to_rgb_array(original), params)
        for view, key in views.items():
            if key is not None:
                variants[view] = enhancements[key].pil
        for view, image in variants.items():
            key = (str(sample["sample_id"]), view)
            if key in completed:
                continue
            object_f1, object_counts = measure_objects(owl, owl_processor, image, source, device,
                                                       args.detector_threshold)
            clip_score = measure_clip(clip, clip_processor, image, source.get("reference_captions", []), device)
            sample_sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
            row = {"sample_id": sample["sample_id"], "source_image_id": source["source_image_id"],
                   "source_sha256": sample_sha, "original_source_sha256": source["sha256"],
                   "view": view, "object_f1": object_f1, "clip_similarity": clip_score,
                   "object_metric": "micro F1 over positively annotated Open Images classes; greedy one-to-one IoU>=0.5",
                   "clip_metric": "mean cosine similarity over localized narratives, linearly mapped [-1,1] to [0,1]",
                   "owl_model": args.owl_model, "clip_model": args.clip_model,
                   "detector_threshold": args.detector_threshold,
                   "source_sha256": source["sha256"], "object_counts": object_counts}
            with args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            completed.add(key)
        if index % 5 == 0 or index == len(sample_rows):
            print(f"samples measured={index}/{len(sample_rows)}; views cached={len(completed)}; elapsed={time.time()-started:.1f}s", flush=True)
    print(json.dumps({"output": str(args.output), "dataset_samples": len(sample_rows), "source_images": len(source_rows), "measurements": len(completed),
                      "elapsed_seconds": round(time.time() - started, 2), "device": str(device)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
