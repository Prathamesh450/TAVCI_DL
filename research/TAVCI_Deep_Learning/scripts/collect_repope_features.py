"""Build separate CRN-v2 object-existence features for corrected RePOPE labels."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import psutil
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl
from research.TAVCI_Deep_Learning.features import FEATURE_SCHEMA, build_crn_features
from src.text_matching import TextMatcher


def local_revision(model_id: str) -> str:
    try:
        from huggingface_hub import try_to_load_from_cache
        config_path = try_to_load_from_cache(model_id, "config.json", revision="main")
        if isinstance(config_path, (str, Path)):
            return Path(config_path).parent.name
    except Exception:
        pass
    return "local_snapshot_unknown"


def object_from_question(question: str) -> str:
    match = re.search(r"\b(?:is|are)\s+there\s+(?:a|an|any|the)?\s*(.+?)\s+in\s+the\s+image\b", question, re.I)
    if not match:
        raise ValueError(f"cannot extract an object category from RePOPE question: {question!r}")
    return re.sub(r"[?.!]+$", "", match.group(1)).strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    parser.add_argument("--owl-model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.device != "cuda" or not torch.cuda.is_available():
        parser.error("the local RePOPE feature profile requires CUDA and does not bypass the resource gate")
    ram = psutil.virtual_memory().available / 1024**3
    free_vram = torch.cuda.mem_get_info()[0] / 1024**3
    if ram < 2.0 or free_vram < 4.0:
        parser.error(f"RePOPE feature model load refused: available RAM={ram:.2f} GiB (need 2.0), free VRAM={free_vram:.2f} GiB (need 4.0)")
    rows = read_jsonl(args.manifest)
    model_revisions = {args.owl_model: local_revision(args.owl_model),
                       args.clip_model: local_revision(args.clip_model)}
    if args.max_rows > 0:
        rows = sorted(rows, key=lambda row: hashlib.sha256(
            f"phase29-repope:{row['source_image_id']}:{row['benchmark_row_index']}".encode()).hexdigest())[:args.max_rows]
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[str(row["source_image_id"])].append(row)
    unique_pair_rows = 0
    duplicate_rows = 0
    for image_id, image_rows in grouped.items():
        unique_questions: dict[str, dict] = {}
        for row in image_rows:
            question = str(row["question"])
            existing = unique_questions.get(question)
            category = str(row.get("category", "unknown"))
            if existing is not None:
                if str(existing["answer"]).casefold() != str(row["answer"]).casefold():
                    raise ValueError(f"conflicting RePOPE labels for duplicate image/question: {image_id}: {question}")
                if category not in existing["benchmark_categories"]:
                    existing["benchmark_categories"].append(category)
                duplicate_rows += 1
                continue
            unique_questions[question] = {**row, "benchmark_categories": [category]}
        grouped[image_id] = list(unique_questions.values())
        unique_pair_rows += len(unique_questions)
    out = args.output_dir.resolve(); cache_dir = out / "per_image"
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = list(cache_dir.glob("*.json"))
    if existing and not args.resume:
        parser.error("per-image RePOPE cache exists; use --resume or choose a new output directory")
    pending = [(image_id, group) for image_id, group in grouped.items()
               if not (cache_dir / (hashlib.sha256(image_id.encode()).hexdigest()[:24] + ".json")).is_file()]
    from transformers import CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor
    print(json.dumps({"stage": "load_cached_models", "ram_available_gib": round(ram, 2),
                      "free_vram_gib": round(free_vram, 2), "owl_model": args.owl_model,
                      "clip_model": args.clip_model, "local_files_only": True}), flush=True)
    owl_processor = Owlv2Processor.from_pretrained(args.owl_model, local_files_only=True)
    owl = Owlv2ForObjectDetection.from_pretrained(args.owl_model, local_files_only=True).to("cuda").eval()
    clip_processor = CLIPProcessor.from_pretrained(args.clip_model, local_files_only=True)
    clip = CLIPModel.from_pretrained(args.clip_model, local_files_only=True).to("cuda").eval()
    matcher = TextMatcher()
    started = time.time()
    for index, (image_id, group) in enumerate(pending, 1):
        image_path = (args.data_root.resolve() / group[0]["image_path"]).resolve()
        if args.data_root.resolve() not in image_path.parents:
            raise ValueError(f"RePOPE image path escapes data root: {image_path}")
        with Image.open(image_path) as opened:
            image = opened.convert("RGB")
        subjects = [object_from_question(row["question"]) for row in group]
        unique_subjects = list(dict.fromkeys(subjects))
        detector_inputs = owl_processor(text=unique_subjects, images=image, return_tensors="pt", padding=True)
        detector_inputs = {key: value.to("cuda") for key, value in detector_inputs.items()}
        with torch.inference_mode():
            detector_output = owl(**detector_inputs)
        target_sizes = torch.tensor([[image.height, image.width]], device="cuda")
        detected = owl_processor.post_process_grounded_object_detection(
            detector_output, target_sizes=target_sizes, threshold=0.10, text_labels=[unique_subjects])[0]
        detections = []
        for label, confidence in zip(detected["labels"].cpu().tolist(), detected["scores"].cpu().tolist()):
            label_index = int(label)
            if 0 <= label_index < len(unique_subjects):
                detections.append({"label": unique_subjects[label_index], "confidence": float(confidence)})
        questions = [str(row["question"]) for row in group]
        clip_inputs = clip_processor(text=questions, images=image, return_tensors="pt", padding=True, truncation=True)
        clip_inputs = {key: value.to("cuda") for key, value in clip_inputs.items()}
        with torch.inference_mode():
            clip_output = clip(**clip_inputs)
            image_features = clip_output.image_embeds / clip_output.image_embeds.norm(dim=-1, keepdim=True)
            text_features = clip_output.text_embeds / clip_output.text_embeds.norm(dim=-1, keepdim=True)
            scores = (text_features @ image_features[0]).float().cpu().tolist()
        feature_rows, label_rows = [], []
        for row, subject, cosine in zip(group, subjects, scores):
            claim_key = hashlib.sha256(f"{image_id}|{row['question']}".encode()).hexdigest()
            claim_id = claim_key[:20]
            claim = {"assertion_key": claim_key, "record_id": claim_id, "text": row["question"],
                     "kind": "object", "subject": subject, "value": subject}
            features = build_crn_features(
                claim=claim, trajectory={"occurrences": [], "state": "unresolved"},
                all_views=("original",), original_claims=[],
                original_verdict={"evidence": [{"kind": "clip", "strength": (float(cosine) + 1.0) / 2.0,
                                                "direction": 1}]},
                detections=detections, matcher=matcher, detector_available=True,
                degradation_type=None, degradation_severity=0.0, ocr_text=None)
            feature_rows.append({"feature_schema": FEATURE_SCHEMA, "source_image_id": image_id,
                                 "image_family": image_id, "claim_id": claim_id,
                                 "caption_model_id": None, "claim_text": row["question"],
                                 "claim_type": "object", "features": features,
                                 "source_image_sha256": row.get("source_image_sha256"),
                                 "source_dataset": "MM-Hallu/RePOPE corrected object-existence benchmark",
                                 "dataset_kind": "public_benchmark_ground_truth_object_existence",
                                 "benchmark_category": row.get("category"),
                                 "benchmark_categories": row["benchmark_categories"],
                                 "ground_truth_label": None, "label_source": None,
                                 "model_provenance": {"owl_model": args.owl_model,
                                                      "owl_model_revision": model_revisions[args.owl_model],
                                                      "owl_processor": args.owl_model,
                                                      "owl_processor_revision": model_revisions[args.owl_model],
                                                      "clip_model": args.clip_model,
                                                      "clip_model_revision": model_revisions[args.clip_model],
                                                      "clip_processor": args.clip_model,
                                                      "clip_processor_revision": model_revisions[args.clip_model],
                                                      "feature_schema": FEATURE_SCHEMA}})
            label_rows.append({"source_image_id": image_id, "claim_id": claim_id,
                               "label": "correct" if str(row["answer"]).casefold() == "yes" else "incorrect",
                               "label_source": "repope_corrected_ground_truth",
                               "benchmark_category": ";".join(row["benchmark_categories"]),
                               "benchmark_row_count_after_dedup": len(row["benchmark_categories"]),
                               "benchmark_answer": row["answer"]})
        image_cache = cache_dir / (hashlib.sha256(image_id.encode()).hexdigest()[:24] + ".json")
        temporary = image_cache.with_suffix(".tmp")
        temporary.write_text(json.dumps({"image_id": image_id, "features": feature_rows,
                                         "labels": label_rows}, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(image_cache)
        elapsed = time.time() - started
        eta = elapsed / index * max(0, len(pending) - index)
        print(json.dumps({"stage": "repope_features", "completed_images": index,
                          "images_remaining": len(pending) - index, "feature_rows_this_run": sum(
                              len(json.loads(path.read_text(encoding="utf-8"))["features"]) for path in cache_dir.glob("*.json")),
                          "elapsed_seconds": round(elapsed, 1), "eta_seconds": round(eta, 1)}), flush=True)
    del clip, owl, clip_processor, owl_processor
    gc.collect(); torch.cuda.empty_cache()
    feature_rows, label_rows = [], []
    for cache_file in sorted(cache_dir.glob("*.json")):
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        feature_rows.extend(payload["features"]); label_rows.extend(payload["labels"])
    feature_path = out / "repope_features.jsonl"
    feature_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in feature_rows),
                            encoding="utf-8")
    label_path = out / "repope_labels.csv"
    with label_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source_image_id", "claim_id", "label", "label_source",
                                                    "benchmark_category", "benchmark_row_count_after_dedup",
                                                    "benchmark_answer"])
        writer.writeheader(); writer.writerows(label_rows)
    final = {"schema": "tavci-phase29-repope-feature-collection-v1", "status": "complete",
             "input_benchmark_rows": len(rows), "image_question_pairs": len(feature_rows),
             "unique_pair_rows_requested": unique_pair_rows,
             "duplicate_image_question_rows_removed": duplicate_rows,
             "source_images": len(grouped),
             "features": str(feature_path), "labels": str(label_path),
             "feature_schema": FEATURE_SCHEMA,
             "model_and_processor_provenance": model_revisions,
             "local_files_only": True,
             "interpretation": "benchmark object-existence claims only; not natural-caption TAVCI claims"}
    (out / "collection_status.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
