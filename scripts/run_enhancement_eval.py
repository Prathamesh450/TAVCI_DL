#!/usr/bin/env python
"""Paired original-versus-enhanced caption evaluation with real local inference.

This script writes captions and an empty human-review sheet. It computes no
caption-quality score: reviewers compare each transformed view with its
untouched original using the same model, prompt, decoding and image ordering.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run_category_eval import CATEGORIES, EXTS, collect

PROMPT = ("Describe this image accurately in one concise sentence. Mention only what is clearly visible. "
          "Do not guess names, brands, or text you cannot read.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, type=Path, help="Category folders, or use --flat for a flat image directory")
    ap.add_argument("--flat", action="store_true", help="Read supported image files directly from --root")
    ap.add_argument("--per-category", type=int, default=5)
    ap.add_argument("--model", default="smolvlm", help="Catalog key or Hugging Face model id")
    ap.add_argument("--quant", choices=("none", "4bit", "8bit"), default="none")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--allow-unquantized", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--run-name", default=time.strftime("enhancement_%Y%m%d_%H%M%S"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "enhancement_eval")
    a = ap.parse_args(argv)

    from PIL import Image
    from src.gpu_memory import MemoryMonitor, MemoryPolicy, MemoryPolicyError
    from src.image_enhancement import apply_enhancements, array_to_pil, pil_to_rgb_array
    from src.model_registry import CATALOG, make_vlm, model_hardware_preflight
    from src.vision_types import VLMError

    if a.flat:
        paths = sorted(p for p in a.root.iterdir() if p.is_file() and p.suffix.lower() in EXTS) if a.root.is_dir() else []
        items = [{"category": "user_images", "path": p, "note": ""} for p in paths[:a.per_category]]
    else:
        items = collect(a.root, a.per_category)
    if not items:
        print(f"No images found in {a.root}", file=sys.stderr)
        return 1

    key = a.model.lower()
    spec = CATALOG.get(key)
    model_id = spec.model_id if spec else a.model
    options = dict(spec.options) if spec else {}
    if a.quant != "none":
        options["quantization"] = a.quant
    elif "quantization" in options:
        options["quantization"] = None
    vlm = None
    if spec:
        from src.model_registry import ModelSpec
        vlm = make_vlm(ModelSpec(**{**spec.__dict__, "options": {**options, "dtype": a.dtype, "max_pixels": a.max_pixels}}))
    else:
        from src.vision_models import HFLocalVLM
        vlm = HFLocalVLM(model_id, dtype=a.dtype, quantization=None if a.quant == "none" else a.quant,
                         max_pixels=a.max_pixels, require_quantization=not a.allow_unquantized)

    policy = MemoryPolicy()
    hw = model_hardware_preflight(vlm, policy, include_alternatives=False)
    if not hw["can_load"]:
        print(json.dumps({"status": "refused_before_inference", "preflight": hw}, indent=2), file=sys.stderr)
        return 2
    if vlm.device != "cuda" and not a.allow_cpu:
        raise MemoryPolicyError("CUDA unavailable; pass --allow-cpu to explicitly permit CPU inference")

    out = a.out_dir / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    monitor = MemoryMonitor()
    rows = []
    load_seconds = None
    error = None
    try:
        t0 = time.perf_counter()
        vlm.load()
        load_seconds = round(time.perf_counter() - t0, 3)
        for item in items:
            path = item["path"]
            with Image.open(path) as source:
                original = source.convert("RGB")
            input_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            variants = {"original": {"image": original, "method": "identity", "parameters": {}, "time_ms": 0.0}}
            for name, enhanced in apply_enhancements(pil_to_rgb_array(original)).items():
                variants[name] = {"image": enhanced.pil, "method": enhanced.method,
                                  "parameters": enhanced.params, "time_ms": round(enhanced.time_ms, 3)}
            rec = {"category": item["category"], "file": path.name, "input_sha256": input_sha,
                   "width": original.width, "height": original.height,
                   "ground_truth_note": item["note"], "model_id": model_id,
                   "conditions": {}}
            # Fixed view ordering keeps paired comparisons and provenance stable.
            for name, variant in variants.items():
                start = time.perf_counter()
                try:
                    response = vlm.generate([variant["image"]], PROMPT, max_tokens=a.max_tokens)
                    caption = {"text": response.text, "seconds": round(time.perf_counter() - start, 3),
                               "output_tokens": response.output_tokens, "error": None}
                except (VLMError, RuntimeError) as exc:
                    caption = {"text": None, "seconds": round(time.perf_counter() - start, 3),
                               "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                rec["conditions"][name] = {"caption": caption, "method": variant["method"],
                                           "parameters": variant["parameters"],
                                           "processing_ms": variant["time_ms"]}
            rows.append(rec)
            print(f"[{item['category']}] {path.name}: original caption generated; {len(variants)-1} paired views")
    except (MemoryPolicyError, VLMError, RuntimeError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        vlm.unload()

    result_kind = "unavailable" if not rows else "actual_inference"
    meta = {"run": a.run_name, "result_kind": result_kind, "error": error,
            "model_id": model_id, "revision": getattr(vlm, "load_info", {}).get("revision"),
            "quantization": a.quant, "device": getattr(vlm, "device", None),
            "load_seconds": load_seconds, "preflight": hw, "n_images": len(rows),
            "conditions": ["original", "denoised", "sharpened", "brightness_contrast", "gamma"],
            "prompt": PROMPT, "max_new_tokens": a.max_tokens, "max_pixels": a.max_pixels,
            "decoding": "adapter defaults; same settings for all views",
            "note": "No automatic metric or improvement claim. The original is the untouched reference; judge paired factual changes and regressions by human review."}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "records.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    review = [f"# Paired enhancement review — {a.run_name}", "",
              f"Model `{model_id}`; result: **{result_kind}**. Each row compares a transformed view against the original caption for the same image.",
              "", "Score original and transformed factual accuracy, objects, actions, attributes, relations, OCR and completeness using 0 (incorrect/omitted), 1 (partial/mixed), 2 (accurate), or NA. Record hallucinations, omissions, improvement, regression and uncertainty. Do not infer improvement from image-quality metrics.", "",
              "| category | file | SHA-256 | transformation | original caption | transformed caption | factual Δ | objects Δ | actions Δ | attributes Δ | relations Δ | OCR Δ | omissions / hallucinations | paired judgement (improved / same / regressed / uncertain) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        original_caption = row["conditions"]["original"]["caption"].get("text") or "ERROR"
        for name, cond in row["conditions"].items():
            if name == "original":
                continue
            caption = cond["caption"].get("text") or "ERROR"
            safe = lambda s: str(s).replace("|", "/").replace("\n", " ")
            review.append(f"| {row['category']} | {row['file']} | {row['input_sha256']} | {name} | {safe(original_caption)} | {safe(caption)} | | | | | | | | |")
    (out / "review.md").write_text("\n".join(review) + "\n", encoding="utf-8")
    print(f"Saved {result_kind} paired records to {out}")
    return 0 if result_kind == "actual_inference" and error is None else 2


if __name__ == "__main__":
    raise SystemExit(main())
