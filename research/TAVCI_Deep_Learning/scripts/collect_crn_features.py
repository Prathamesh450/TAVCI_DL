"""Run Standard TAVCI on real images and cache pre-inspection CRN features."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.image_enhancement import load_image
from src.model_registry import build_toolbox, config_from_env, unload_all
from src.llama_cpp_backend import _listener_process_info
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
from research.TAVCI_Deep_Learning.data import read_jsonl
from research.TAVCI_Deep_Learning.integration import DAInference


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int, default=0, help="0 uses all source images")
    parser.add_argument("--mode", choices=("quick", "balanced", "detailed"), default="balanced")
    parser.add_argument("--targeted-budget", type=int, default=0,
                        help="Keep at zero for collection; collection records pre-inspection features.")
    parser.add_argument("--extra-call-budget", type=int, default=16)
    parser.add_argument("--device-profile", choices=("standard_cpu", "configured_local"), default="standard_cpu")
    parser.add_argument("--qwen-only", action="store_true", help="Skip auxiliary grounding/OCR specialists.")
    parser.add_argument("--da-checkpoint", type=Path,
                        help="Optional eligible DA-CNN; predictions choose views and fill degradation features.")
    parser.add_argument("--benefit-threshold", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.targeted_budget != 0:
        parser.error("pre-inspection collection must not perform targeted inspection; use --targeted-budget 0")
    source_manifest = args.dataset_manifest.resolve()
    source_root = source_manifest.parent
    records = read_jsonl(source_manifest)
    if args.max_images > 0:
        records = records[:args.max_images]
    if not records:
        parser.error("dataset manifest has no selected images")
    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    full_dir = out / "analysis"; full_dir.mkdir(exist_ok=True)
    features_path = out / "crn_features.jsonl"
    done_path = out / "completed_images.json"
    if not args.resume and (features_path.exists() or done_path.exists()):
        raise FileExistsError(f"feature output already exists; use --resume or choose a new directory: {out}")
    completed = set(json.loads(done_path.read_text(encoding="utf-8"))) if args.resume and done_path.is_file() else set()
    if args.resume and features_path.is_file():
        for line in features_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed.add(str(json.loads(line).get("source_image_id", "")))

    env = dict(os.environ)
    cfg = config_from_env(env=env)
    cfg.mode = "local"
    cfg.standard_cpu_mode = args.device_profile == "standard_cpu"
    if cfg.standard_cpu_mode:
        cfg.roles["local"] = "gguf-qwen2.5-vl-3b-cpu"
    cfg.verification_strategy = "self"
    cfg.verification_prompt_version = "development-neutral-observation-first-v1"
    cfg.sequential_model_loading = True
    cfg.max_calls = max(30, int(args.extra_call_budget) + 12)
    cfg.max_cost_usd = None
    toolbox, report = build_toolbox(cfg)
    if toolbox is None:
        raise RuntimeError("configured Standard TAVCI toolbox is unavailable: " +
                           "; ".join(getattr(report, "messages", []) or ["no diagnostics returned"]))
    try:
        toolbox.standard_cpu_mode = cfg.standard_cpu_mode
        toolbox.verification_sequential_loading = True
        generator_server = getattr(toolbox.generator, "server", None)
        if generator_server is not None and not generator_server.status().get("running"):
            # Reuse the existing Standard server profile and its checks. A live
            # listener is attached only through the adapter's verified path.
            listener = _listener_process_info(int(generator_server.port))
            if listener.get("listening"):
                toolbox.generator.attach_to_existing_server()
            else:
                generator_server.start()
        da_inference = (DAInference.from_checkpoint(args.da_checkpoint, device="cuda" if __import__("torch").cuda.is_available() else "cpu",
                                                    benefit_threshold=args.benefit_threshold)
                        if args.da_checkpoint else None)
        pipeline_config = UnderstandingConfig(
            mode=args.mode, enable_enhancement=False, use_writer=False,
            enable_tavci=True, tavci_transformations=("denoised", "sharpened", "brightness_contrast", "gamma"),
            tavci_targeted_claim_limit=0, tavci_extra_call_budget=args.extra_call_budget,
            tavci_use_grounder=not args.qwen_only, tavci_use_ocr=False,
            verification_strategy="self", verification_model_id=None,
            verification_prompt_version=cfg.verification_prompt_version,
            verification_sequential_model_loading=True,
            development_caption_reconstruction=False,
            development_execution_profile="qwen_only_lightweight" if args.qwen_only else "full_evidence_enabled",
            analysis_input_signature="phase28-standard-tavci-real-dataset",
            collect_crn_features=True)
        started = time.time()
        for index, source in enumerate(records, 1):
            source_id = str(source["source_image_id"])
            if source_id in completed:
                continue
            image_path = (source_root / source["image_path"]).resolve()
            if source_root not in image_path.parents or not image_path.is_file():
                raise ValueError(f"source image path is missing or unsafe: {source.get('image_path')}")
            with Image.open(image_path) as opened:
                image = load_image(opened.copy(), max_side=768)
            degradation = da_inference.analyze_degradation(image) if da_inference else {}
            run_config = replace(pipeline_config,
                tavci_transformations=tuple(degradation.get("recommended_tavci_transformations", ()))
                    if da_inference else pipeline_config.tavci_transformations,
                crn_degradation_context=degradation)
            result = UnderstandingPipeline(toolbox, run_config).run(image)
            full_json = _result_dict(result)
            analysis_path = full_dir / f"{source_id}.json"
            analysis_path.write_text(json.dumps(full_json, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            collection = ((full_json.get("tavci") or {}).get("preinspection_feature_collection") or {})
            rows = collection.get("rows") or []
            with features_path.open("a", encoding="utf-8") as stream:
                for row in rows:
                    stream.write(json.dumps({**row, "source_image_id": source_id,
                        "image_family": source.get("image_family", source_id), "source_image_sha256": source.get("sha256"),
                        "source_dataset": source.get("dataset"), "collection_split": source.get("split"),
                        "image_path": source["image_path"], "analysis_result_path": str(analysis_path.relative_to(out))},
                        ensure_ascii=False, sort_keys=True) + "\n")
            completed.add(source_id)
            done_path.write_text(json.dumps(sorted(completed), indent=2) + "\n", encoding="utf-8")
            progress = {"schema": "tavci-phase28-feature-collection-progress-v1", "dataset_manifest": str(source_manifest),
                "dataset_manifest_sha256": hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
                "requested_images": len(records), "completed_images": len(completed), "current_source_image_id": source_id,
                "feature_rows_total": sum(1 for line in features_path.read_text(encoding="utf-8").splitlines() if line.strip()),
                "elapsed_seconds": round(time.time() - started, 2), "model_provider": toolbox.generator.provider,
                "model_id": toolbox.generator.model_id, "verification_is_independent": False,
                "da_checkpoint_sha256": da_inference.checkpoint_sha256 if da_inference else None,
                "view_policy": degradation.get("recommended_tavci_transformations", ["all four fixed views"])
                    if da_inference else "all four fixed views",
                "ground_truth_labels_used": False, "status": "running"}
            (out / "progress.json").write_text(json.dumps(progress, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(progress), flush=True)
        final = json.loads((out / "progress.json").read_text(encoding="utf-8")) if (out / "progress.json").exists() else {}
        final.update({"status": "complete", "completed_images": len(completed),
                      "feature_rows_total": sum(1 for line in features_path.read_text(encoding="utf-8").splitlines() if line.strip()),
                      "elapsed_seconds": round(time.time() - started, 2)})
        (out / "progress.json").write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(final, indent=2))
    finally:
        unload_all(toolbox)
    return 0


def _result_dict(result) -> dict:
    return result.to_dict() if hasattr(result, "to_dict") else dict(result)


if __name__ == "__main__":
    raise SystemExit(main())
