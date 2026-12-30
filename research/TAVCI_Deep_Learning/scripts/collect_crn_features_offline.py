"""Collect cached TAVCI-style claims/features with local Hugging Face models only.

The collector checks its own RAM/VRAM budget, generates captions sequentially,
then unloads the VLM before loading OWLv2 and CLIP for the shared v2 feature
builder. It never creates human labels or uses targeted-inspection outcomes.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EnhancementParams
from research.TAVCI_Deep_Learning.data import read_jsonl
from research.TAVCI_Deep_Learning.features import FEATURE_SCHEMA, build_crn_features
from src.claim_verifier import ClaimExtractor
from src.image_enhancement import apply_enhancements, pil_to_rgb_array
from src.tavci import align_claims
from src.text_matching import TextMatcher


VIEWS = ("original", "denoised", "sharpened", "brightness_contrast", "gamma")
PROMPT = "Describe only clearly visible objects, attributes, actions, and spatial relations in this image. Use one concise paragraph. Do not infer intent or events outside the image."


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def local_revision(model_id: str) -> str:
    try:
        from huggingface_hub import try_to_load_from_cache
        config_path = try_to_load_from_cache(model_id, "config.json", revision="main")
        if isinstance(config_path, (str, Path)):
            return Path(config_path).parent.name
    except Exception:
        pass
    return "local_snapshot_unknown"


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def resource_gate(*, required_ram_gib: float = 2.0, required_vram_gib: float = 3.0) -> dict[str, Any]:
    ram = psutil.virtual_memory().available / 1024**3
    if not torch.cuda.is_available():
        raise RuntimeError("offline SmolVLM collection needs CUDA; CPU fallback is disabled by this resource profile")
    free, total = torch.cuda.mem_get_info()
    vram = free / 1024**3
    status = {"available_ram_gib": round(ram, 3), "required_ram_gib": required_ram_gib,
              "free_vram_gib": round(vram, 3), "required_vram_gib": required_vram_gib,
              "total_vram_gib": round(total / 1024**3, 3)}
    if ram < required_ram_gib or vram < required_vram_gib:
        raise RuntimeError("offline collector resource gate refused model load: " + json.dumps(status))
    return status


def load_caption_model(model_id: str):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    model.to("cuda").eval()
    return processor, model


@torch.inference_mode()
def generate_caption(processor, model, image: Image.Image) -> str:
    messages = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    batch = processor(text=prompt, images=image, return_tensors="pt")
    batch = {key: value.to("cuda") if hasattr(value, "to") else value for key, value in batch.items()}
    generated = model.generate(**batch, max_new_tokens=110, do_sample=False)
    prompt_tokens = batch.get("input_ids").shape[1]
    caption = processor.batch_decode(generated[:, prompt_tokens:], skip_special_tokens=True)[0].strip()
    if not caption:
        raise RuntimeError("local VLM returned an empty caption")
    return caption


def extract_captions(records: list[dict[str, Any]], root: Path, out: Path, *, model_id: str,
                     model_revision: str, resume: bool, required_ram_gib: float,
                     required_vram_gib: float) -> dict[str, Any]:
    captions_path = out / "captions.jsonl"
    completed: set[tuple[str, str, str]] = set()
    if resume and captions_path.is_file():
        for row in read_jsonl(captions_path):
            if str(row.get("model_id", "")) == model_id:
                completed.add((str(row["source_image_id"]), str(row["view"]), model_id))
    pending = [(record, view) for record in records for view in VIEWS
               if (str(record["source_image_id"]), view, model_id) not in completed]
    if not pending:
        return {"model_id": model_id, "status": "cached", "caption_rows": len(completed)}
    resource = resource_gate(required_ram_gib=required_ram_gib, required_vram_gib=required_vram_gib)
    print(json.dumps({"stage": "local_vlm_load", "model_id": model_id,
                      "resource_gate": resource}, sort_keys=True), flush=True)
    processor, model = load_caption_model(model_id)
    started = time.time()
    by_id = {str(row["source_image_id"]): row for row in records}
    params = EnhancementParams()
    image_cache: dict[str, dict[str, Image.Image]] = {}
    for index, (record, view) in enumerate(pending, 1):
        source_id = str(record["source_image_id"])
        if source_id not in image_cache:
            image_path = (root / record["image_path"]).resolve()
            if root not in image_path.parents or not image_path.is_file():
                raise ValueError(f"image path is missing or escapes the data root: {record.get('image_path')}")
            with Image.open(image_path) as opened:
                original = opened.convert("RGB")
            enhanced = apply_enhancements(pil_to_rgb_array(original), params)
            image_cache[source_id] = {
                "original": original,
                "denoised": enhanced["denoised"].pil,
                "sharpened": enhanced["sharpened"].pil,
                "brightness_contrast": enhanced["brightness_contrast"].pil,
                "gamma": enhanced["gamma"].pil,
            }
        caption = generate_caption(processor, model, image_cache[source_id][view])
        append_jsonl(captions_path, {
            "schema": "tavci-phase29-offline-caption-v1", "source_image_id": source_id,
            "image_family": record.get("image_family", source_id), "view": view,
            "caption": caption, "model_id": model_id, "model_revision": model_revision,
            "processor_id": model_id, "processor_revision": model_revision,
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
            "deterministic_decode": True, "source_image_sha256": record.get("sha256"),
        })
        completed.add((source_id, view, model_id))
        if index % 5 == 0 or index == len(pending):
            elapsed = time.time() - started
            eta = elapsed / index * (len(pending) - index) if index else None
            progress = {"stage": "captioning", "views_completed_this_run": index,
                        "views_remaining_this_run": len(pending) - index,
                        "cached_views_total": len(completed), "elapsed_seconds": round(elapsed, 1),
                        "eta_seconds": round(eta, 1) if eta is not None else 0.0}
            (out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(progress), flush=True)
    del model, processor, image_cache, by_id
    gc.collect()
    torch.cuda.empty_cache()
    return {"model_id": model_id, "status": "complete", "new_caption_rows": len(pending),
            "resource_gate": resource}


def run_detector_and_features(records: list[dict[str, Any]], root: Path, out: Path, *,
                              caption_models: list[str], model_revisions: dict[str, str],
                              owl_id: str, clip_id: str,
                              resume: bool) -> dict[str, Any]:
    from transformers import CLIPModel, CLIPProcessor, Owlv2ForObjectDetection, Owlv2Processor

    captions = read_jsonl(out / "captions.jsonl")
    caption_index: dict[str, dict[str, dict[str, str]]] = {}
    for row in captions:
        caption_index.setdefault(str(row["model_id"]), {}).setdefault(str(row["source_image_id"]), {})[
            str(row["view"])] = str(row["caption"])
    features_path = out / "crn_features.jsonl"
    feature_cache_dir = out / "features_by_image"
    feature_cache_dir.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str]] = set()
    if resume:
        for cache_file in feature_cache_dir.glob("*.json"):
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                done.add((str(cached["source_image_id"]), str(cached["caption_model_id"])))
            except (OSError, json.JSONDecodeError, KeyError):
                cache_file.unlink(missing_ok=True)
    pending = [(row, model_id) for row in records for model_id in caption_models
               if (str(row["source_image_id"]), model_id) not in done]
    if not pending:
        complete_features = []
        for cache_file in sorted(feature_cache_dir.glob("*.json")):
            complete_features.extend(json.loads(cache_file.read_text(encoding="utf-8"))["features"])
        features_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                               for row in complete_features), encoding="utf-8")
        return {"status": "complete", "features": str(features_path), "image_model_pairs": len(done)}
    resource = resource_gate()
    print(json.dumps({"stage": "evidence_model_load", "owl_model": owl_id,
                      "clip_model": clip_id, "resource_gate": resource}, sort_keys=True), flush=True)
    owl_processor = Owlv2Processor.from_pretrained(owl_id, local_files_only=True)
    owl = Owlv2ForObjectDetection.from_pretrained(owl_id, local_files_only=True).to("cuda").eval()
    clip_processor = CLIPProcessor.from_pretrained(clip_id, local_files_only=True)
    clip = CLIPModel.from_pretrained(clip_id, local_files_only=True).to("cuda").eval()
    matcher = TextMatcher()
    started = time.time()
    all_rows = 0
    for index, (source, caption_model_id) in enumerate(pending, 1):
        source_id = str(source["source_image_id"])
        captions_by_view = caption_index.get(caption_model_id, {}).get(source_id, {})
        missing = set(VIEWS) - set(captions_by_view)
        if missing:
            raise ValueError(f"caption cache is incomplete for {source_id}: {sorted(missing)}")
        image_path = (root / source["image_path"]).resolve()
        with Image.open(image_path) as opened:
            original = opened.convert("RGB")
        claims_by_view = {view: ClaimExtractor().extract(captions_by_view[view], view) for view in VIEWS}
        trajectories, occurrences = align_claims(claims_by_view, matcher)
        trajectory_by_group = {trajectory.group_id: trajectory for trajectory in trajectories}
        unique_claims = {}
        claim_group = {}
        for occurrence in occurrences:
            unique_claims.setdefault(occurrence.claim.assertion_key, occurrence.claim)
            claim_group.setdefault(occurrence.claim.assertion_key, occurrence.group_id)
        claims = list(unique_claims.values())
        subjects = list(dict.fromkeys(str(claim.subject).strip() for claim in claims
                                      if claim.kind == "object" and str(claim.subject).strip()))
        detections: list[dict[str, Any]] = []
        if subjects:
            detector_inputs = owl_processor(text=subjects, images=original, return_tensors="pt", padding=True)
            detector_inputs = {key: value.to("cuda") for key, value in detector_inputs.items()}
            with torch.inference_mode():
                detector_output = owl(**detector_inputs)
            target_sizes = torch.tensor([[original.height, original.width]], device="cuda")
            detector_result = owl_processor.post_process_grounded_object_detection(
                detector_output, target_sizes=target_sizes, threshold=0.10, text_labels=[subjects])[0]
            for label, confidence, box in zip(detector_result["labels"].cpu().tolist(),
                                              detector_result["scores"].cpu().tolist(),
                                              detector_result["boxes"].cpu().tolist()):
                label_index = int(label)
                if 0 <= label_index < len(subjects):
                    detections.append({"label": subjects[label_index], "confidence": float(confidence),
                                       "box_xyxy": [float(value) for value in box]})
        clip_scores: dict[str, float] = {}
        if claims:
            texts = [str(claim.text) for claim in claims]
            clip_inputs = clip_processor(text=texts, images=original, return_tensors="pt", padding=True,
                                         truncation=True)
            clip_inputs = {key: value.to("cuda") for key, value in clip_inputs.items()}
            with torch.inference_mode():
                clip_output = clip(**clip_inputs)
                image_features = clip_output.image_embeds / clip_output.image_embeds.norm(dim=-1, keepdim=True)
                text_features = clip_output.text_embeds / clip_output.text_embeds.norm(dim=-1, keepdim=True)
                similarity = (text_features @ image_features[0]).float().cpu().numpy()
            clip_scores = {claim.assertion_key: float((score + 1.0) / 2.0)
                           for claim, score in zip(claims, similarity)}
        original_claims = claims_by_view["original"]
        feature_rows = []
        for claim in claims:
            trajectory = trajectory_by_group[claim_group[claim.assertion_key]]
            score = clip_scores.get(claim.assertion_key, 0.0)
            verdict = {"evidence": [{"kind": "clip", "strength": score, "direction": 1}]}
            features = build_crn_features(
                claim=claim, trajectory=trajectory, all_views=VIEWS,
                original_claims=original_claims, original_verdict=verdict,
                detections=detections, matcher=matcher, detector_available=bool(subjects),
                degradation_type=None, degradation_severity=0.0, ocr_text=None)
            claim_id = hashlib.sha256(f"{caption_model_id}|{claim.assertion_key}".encode("utf-8")).hexdigest()[:20]
            feature_rows.append({
                "feature_schema": FEATURE_SCHEMA, "source_image_id": source_id,
                "image_family": source.get("image_family", source_id), "claim_id": claim_id,
                "caption_model_id": caption_model_id,
                "assertion_key": claim.assertion_key, "claim_text": claim.text,
                "claim_type": claim.kind, "semantic_group_id": trajectory.group_id,
                "image_path": source["image_path"],
                "trajectory_state": trajectory.state, "features": features,
                "source_image_sha256": source.get("sha256"),
                "source_dataset": source.get("dataset"),
                "dataset_kind": ("rights_cleared_public_images" if source.get("source_page_license_verified")
                                 else "unattested_local_images"),
                "model_provenance": {"caption_model": caption_model_id,
                                     "caption_model_revision": model_revisions.get(caption_model_id),
                                     "caption_processor": caption_model_id,
                                     "caption_processor_revision": model_revisions.get(caption_model_id),
                                     "owl_model": owl_id, "clip_model": clip_id,
                                     "feature_schema": FEATURE_SCHEMA},
                "ground_truth_label": None, "label_source": None,
            })
            all_rows += 1
        cache_key = hashlib.sha256(f"{source_id}|{caption_model_id}".encode()).hexdigest()[:24]
        cached_pair = {"source_image_id": source_id, "caption_model_id": caption_model_id,
                       "captions_by_view": captions_by_view, "detections": detections,
                       "clip_similarity_by_assertion_key": clip_scores, "features": feature_rows,
                       "model_ids": {"caption": caption_model_id, "owl": owl_id, "clip": clip_id},
                       "feature_schema": FEATURE_SCHEMA}
        cache_path = feature_cache_dir / f"{cache_key}.json"
        temporary = cache_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(cached_pair, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(cache_path)
        elapsed = time.time() - started
        eta = elapsed / index * (len(pending) - index) if index else None
        progress = {"stage": "feature_building", "completed_images_this_run": index,
                    "remaining_images_this_run": len(pending) - index,
                    "completed_image_model_pairs": len(done) + index, "feature_rows_written_this_run": all_rows,
                    "elapsed_seconds": round(elapsed, 1), "eta_seconds": round(eta, 1) if eta is not None else 0.0}
        (out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(progress), flush=True)
    del clip, owl, clip_processor, owl_processor
    gc.collect()
    torch.cuda.empty_cache()
    complete_features = []
    for cache_file in sorted(feature_cache_dir.glob("*.json")):
        complete_features.extend(json.loads(cache_file.read_text(encoding="utf-8"))["features"])
    features_path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                           for row in complete_features), encoding="utf-8")
    return {"status": "complete", "features": str(features_path), "image_model_pairs": len(records) * len(caption_models),
            "feature_rows_written_this_run": all_rows, "raw_outputs_cached": True,
            "elapsed_seconds": round(time.time() - started, 2)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path,
                        default=Path("research/TAVCI_Deep_Learning/data/phase28_openimages/dataset_manifest.jsonl"))
    parser.add_argument("--data-root", type=Path,
                        default=Path("research/TAVCI_Deep_Learning/data/phase28_openimages"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=0, help="0 uses all source images")
    parser.add_argument("--seed", type=int, default=2901)
    parser.add_argument("--model-id", default="HuggingFaceTB/SmolVLM-Instruct")
    parser.add_argument("--include-qwen", action="store_true",
                        help="Also try cached Qwen2.5-VL-3B after SmolVLM. A separate 4 GiB RAM/6.5 GiB VRAM gate applies.")
    parser.add_argument("--qwen-model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--owl-model", default="google/owlv2-base-patch16-ensemble")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source_manifest = args.dataset_manifest.resolve()
    root = args.data_root.resolve()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    existing_outputs = [out / name for name in ("captions.jsonl", "crn_features.jsonl", "collection_status.json")]
    if not args.resume and any(path.exists() for path in existing_outputs):
        raise FileExistsError(f"Phase 29 offline output already exists; use --resume or choose a new directory: {out}")
    records = read_jsonl(source_manifest)
    if args.max_images > 0:
        records = sorted(records, key=lambda row: hashlib.sha256(
            f"phase29-offline:{args.seed}:{row['source_image_id']}".encode()).hexdigest())[:args.max_images]
    if not records:
        parser.error("source manifest has no images")
    caption_models = [args.model_id] + ([args.qwen_model_id] if args.include_qwen else [])
    model_revisions = {model_id: local_revision(model_id) for model_id in caption_models}
    model_revisions[args.owl_model] = local_revision(args.owl_model)
    model_revisions[args.clip_model] = local_revision(args.clip_model)
    provenance = {"schema": "tavci-phase29-offline-collector-v1", "dataset_manifest": str(source_manifest),
                  "dataset_manifest_sha256": sha256_file(source_manifest), "selected_images": len(records),
                  "seed": args.seed, "caption_model_ids": caption_models, "model_revisions": model_revisions,
                  "caption_processor_ids": caption_models,
                  "caption_prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
                  "owl_model_id": args.owl_model, "clip_model_id": args.clip_model,
                  "feature_schema": FEATURE_SCHEMA, "local_files_only": True,
                  "sequential_model_lifecycle": [*caption_models, args.owl_model, args.clip_model],
                  "human_labels_included": False}
    (out / "collector_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    model_status = []
    for model_index, model_id in enumerate(caption_models):
        required_ram = 2.0 if model_index == 0 else 4.0
        required_vram = 3.0 if model_index == 0 else 6.5
        try:
            status = extract_captions(records, root, out, model_id=model_id,
                                      model_revision=model_revisions[model_id],
                                      resume=args.resume, required_ram_gib=required_ram,
                                      required_vram_gib=required_vram)
        except (RuntimeError, OSError, ValueError) as exc:
            if model_index == 0:
                raise
            status = {"model_id": model_id, "status": "skipped_by_local_gate_or_unavailable",
                      "reason": f"{type(exc).__name__}: {exc}"}
        model_status.append(status)
    available_models = [row["model_id"] for row in model_status
                        if row["status"] in {"complete", "cached"}]
    final = run_detector_and_features(records, root, out, caption_models=available_models,
                                      model_revisions=model_revisions,
                                      owl_id=args.owl_model,
                                      clip_id=args.clip_model, resume=args.resume)
    final.update({"caption_rows": len(read_jsonl(out / "captions.jsonl")),
                  "feature_rows": len(read_jsonl(out / "crn_features.jsonl")),
                  "model_status": model_status, "provenance": str(out / "collector_provenance.json")})
    (out / "collection_status.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
