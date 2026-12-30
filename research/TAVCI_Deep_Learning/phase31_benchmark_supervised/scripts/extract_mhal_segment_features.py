"""Extract label-blind original-image OWLv2 and CLIP features for M-HalDetect spans."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.claim_verifier import ClaimExtractor

BASE_NAMES = (
    "occurrence_fraction", "support_fraction", "appearance_count_norm", "disappearance_count_norm",
    "trajectory_conflict", "original_caption_agreement", "detector_confidence_max",
    "detector_confidence_mean", "detector_missing", "detector_no_subject_match",
    "clip_support_strength", "clip_missing", "ocr_consistency", "ocr_missing",
    "degradation_severity", "degradation_missing", "degradation_clean", "degradation_noisy",
    "degradation_low_light", "degradation_blurred", "degradation_low_contrast", "degradation_unknown",
    "claim_object", "claim_attribute", "claim_count", "claim_relation", "claim_text", "claim_action", "claim_other",
)
CAPTION_NAMES = (
    "caption_object_mention_original", "caption_object_mention_fraction",
    "caption_object_mention_transformed_fraction", "caption_object_mention_transformed_std",
    "caption_object_mention_any_transformed", "caption_object_mention_all_transformed",
    "caption_presence_change_fraction", "caption_transformation_only_appearance",
    "caption_disappearance", "caption_cross_view_instability", "caption_transform_missing",
)
CLAIM_KINDS = ("object", "attribute", "count", "relation", "text", "action", "other")
OWL_ID = "google/owlv2-base-patch16-ensemble"
CLIP_ID = "openai/clip-vit-base-patch32"


def local_revision(model_id: str) -> str:
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_id, "config.json", revision="main")
        if isinstance(path, (str, Path)):
            return Path(path).parent.name
    except Exception:
        pass
    return "local_snapshot_unknown"


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def clip_embedding(output: Any) -> torch.Tensor:
    """Support CLIP APIs returning tensors, tuples, or pooled model outputs."""
    if hasattr(output, "pooler_output"):
        output = output.pooler_output
    elif isinstance(output, (tuple, list)):
        output = output[0]
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"unsupported CLIP feature return type: {type(output).__name__}")
    return output


def build_feature_map(clip_score: float, subject_scores: dict[str, float], subjects: list[str],
                      claim_kinds: list[str]) -> dict[str, float]:
    kind_counts = Counter(claim_kinds)
    kind = max(CLAIM_KINDS, key=lambda value: (kind_counts.get(value, 0), -CLAIM_KINDS.index(value)))
    matched = [float(subject_scores.get(subject, 0.0)) for subject in subjects]
    features = {name: 0.0 for name in (*BASE_NAMES, *CAPTION_NAMES)}
    features.update({
        "original_caption_agreement": 1.0,
        "detector_confidence_max": max(matched, default=0.0),
        "detector_confidence_mean": float(np.mean(matched)) if matched else 0.0,
        "detector_missing": float(not subjects),
        "detector_no_subject_match": float(bool(subjects) and not any(value > 0 for value in matched)),
        "clip_support_strength": max(0.0, min(1.0, float(clip_score))), "clip_missing": 0.0,
        "ocr_missing": 1.0, "degradation_missing": 1.0, "degradation_unknown": 1.0,
        f"claim_{kind}": 1.0,
        "caption_object_mention_original": 1.0,
        "caption_transform_missing": 1.0,
    })
    return features


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--detector-threshold", type=float, default=0.10)
    args = parser.parse_args()
    source_rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in source_rows:
        groups[str(row["source_image_id"])].append(row)
    out = args.output_dir
    cache_dir = out / "features_by_image"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_index: dict[str, Path] = {}
    for path in cache_dir.glob("*.json") if args.resume else []:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            cache_index[str(payload["source_image_id"])] = path
        except (OSError, ValueError, KeyError):
            path.unlink(missing_ok=True)
    pending = [image_id for image_id in groups if image_id not in cache_index]
    if pending:
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable; feature extraction stopped because this run profile needs the cached vision models")
        available_ram = psutil.virtual_memory().available / 1024**3
        free_vram, total_vram = torch.cuda.mem_get_info()
        free_vram_gib = free_vram / 1024**3
        if available_ram < 2.0 or free_vram_gib < 3.0:
            parser.error(f"resource gate refused model load: RAM {available_ram:.2f} GiB, VRAM {free_vram_gib:.2f} GiB")
        from transformers import CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor
        from src.text_matching import TextMatcher
        device = torch.device("cuda")
        owl_processor = Owlv2Processor.from_pretrained(OWL_ID, local_files_only=True)
        owl = Owlv2ForObjectDetection.from_pretrained(OWL_ID, local_files_only=True).to(device).eval()
        clip_processor = CLIPProcessor.from_pretrained(CLIP_ID, local_files_only=True)
        clip = CLIPModel.from_pretrained(CLIP_ID, local_files_only=True).to(device).eval()
        extractor, matcher = ClaimExtractor(), TextMatcher()
        started = time.time()
        for image_index, image_id in enumerate(pending, 1):
            rows = groups[image_id]
            image_path = Path(rows[0]["image_path"]).resolve()
            with Image.open(image_path) as stream:
                image = stream.convert("RGB")
            texts = [str(row["segment_text"]) for row in rows]
            parsed_by_record: dict[str, dict[str, Any]] = {}
            all_subjects = set()
            for row in rows:
                claims = extractor.extract(str(row["segment_text"]), "original")
                subjects = sorted({str(getattr(claim, "subject", "") or "").strip()
                                   for claim in claims if str(getattr(claim, "subject", "") or "").strip()})
                kinds = [str(getattr(claim, "kind", "other")).casefold() for claim in claims]
                kinds = [kind if kind in CLAIM_KINDS else "other" for kind in kinds]
                parsed_by_record[str(row["record_id"])] = {"subjects": subjects, "kinds": kinds}
                all_subjects.update(subjects)
            clip_images = clip_processor(images=image, return_tensors="pt")
            with torch.inference_mode():
                image_vec = clip_embedding(clip.get_image_features(pixel_values=clip_images["pixel_values"].to(device)))
                image_vec = image_vec / image_vec.norm(dim=-1, keepdim=True)
                sims = []
                for offset in range(0, len(texts), 64):
                    text_batch = clip_processor(text=texts[offset:offset + 64], return_tensors="pt",
                                                padding=True, truncation=True)
                    text_vec = clip_embedding(clip.get_text_features(input_ids=text_batch["input_ids"].to(device),
                                                                      attention_mask=text_batch["attention_mask"].to(device)))
                    text_vec = text_vec / text_vec.norm(dim=-1, keepdim=True)
                    sims.extend(((text_vec @ image_vec[0]).float().cpu().numpy() + 1.0) / 2.0)
            segment_clip = {str(row["record_id"]): float(sims[i]) for i, row in enumerate(rows)}
            subjects = sorted(all_subjects)
            subject_scores = {subject: 0.0 for subject in subjects}
            if subjects:
                for offset in range(0, len(subjects), 32):
                    chunk = subjects[offset:offset + 32]
                    owl_inputs = owl_processor(text=chunk, images=image, return_tensors="pt", padding=True)
                    owl_inputs = {key: value.to(device) for key, value in owl_inputs.items()}
                    with torch.inference_mode():
                        output = owl(**owl_inputs)
                    target_size = torch.tensor([[image.height, image.width]], device=device)
                    result = owl_processor.post_process_grounded_object_detection(
                        output, target_sizes=target_size, threshold=args.detector_threshold,
                        text_labels=[chunk])[0]
                    for label, confidence in zip(result["labels"].cpu().tolist(), result["scores"].cpu().tolist()):
                        index = int(label)
                        if 0 <= index < len(chunk):
                            subject_scores[chunk[index]] = max(subject_scores[chunk[index]], float(confidence))
            feature_rows = []
            for row in rows:
                parsed = parsed_by_record[str(row["record_id"])]
                feature_rows.append({"record_id": row["record_id"],
                                     "feature_schema": "tavci-phase31-mhal-preinspection-v1",
                                     "features": build_feature_map(segment_clip[str(row["record_id"])],
                                                                   subject_scores, parsed["subjects"], parsed["kinds"])})
            cache_path = cache_dir / f"{hashlib.sha256(image_id.encode()).hexdigest()[:24]}.json"
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({"source_image_id": image_id, "features": feature_rows},
                                            ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
            temporary.replace(cache_path)
            cache_index[image_id] = cache_path
            if image_index % 5 == 0 or image_index == len(pending):
                print(json.dumps({"stage": "mhal_original_evidence", "images_done": image_index,
                                  "images_total": len(pending), "cached_images": len(cache_index),
                                  "elapsed_seconds": round(time.time() - started, 1)}, sort_keys=True), flush=True)
        del owl, clip, owl_processor, clip_processor
        gc.collect()
        torch.cuda.empty_cache()
    cache_by_record = {}
    for path in cache_index.values():
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["features"]:
            cache_by_record[str(row["record_id"])] = row
    if set(cache_by_record) != {str(row["record_id"]) for row in source_rows}:
        parser.error("feature cache does not cover every frozen M-HalDetect span")
    output_rows = []
    for row in source_rows:
        cached = cache_by_record[str(row["record_id"])]
        # Ground-truth labels are attached after all image/text features have been computed.
        output_rows.append({**row, "claim_id": row["record_id"], "features": cached["features"],
                            "feature_schema": cached["feature_schema"], "feature_label_excluded": True})
    output_path = out / "mhal_segment_features.jsonl"
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in output_rows), encoding="utf-8")
    report = {
        "schema": "tavci-phase31-mhal-feature-report-v1", "dataset": "M-HalDetect",
        "images": len(groups), "segments": len(output_rows), "feature_names": [*BASE_NAMES, *CAPTION_NAMES],
        "model_ids": {"clip": CLIP_ID, "clip_revision": local_revision(CLIP_ID),
                      "owlv2": OWL_ID, "owlv2_revision": local_revision(OWL_ID)},
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "caption_transformation_features_missing": True,
        "transform_missing_indicator": "caption_transform_missing=1 for all M-HalDetect records; transformed captions were not acquired for this subset",
        "label_leakage": False,
        "feature_hash": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "limitations": ["Features are extracted for benchmark response spans without mapping them into atomic facts.",
                        "Only original-image OWLv2 and CLIP evidence is available in this subset; transformation-aware performance is evaluated separately on RePOPE.",
                        "Original-image detector queries use object subjects parsed from each span; unparsed spans have detector_missing=1."],
    }
    (out / "feature_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"feature_rows": len(output_rows), "output": str(output_path),
                      "device": report["device"], "transform_missing": True}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
