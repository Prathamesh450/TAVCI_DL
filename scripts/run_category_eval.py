#!/usr/bin/env python
"""Run the primary VLM (REAL inference, same loader as the smoke test) over a folder of images grouped by category and write the raw
outputs plus a review sheet for YOUR judgement. No metric is computed: without ground truth the only honest scoring is a human reading.

    eval_images/
        anime_illustrations/*.png human_photos/*.jpg animals/*.jpg architecture/*.jpg
        landscapes/*.jpg everyday_objects/*.jpg technology/*.jpg vehicles/*.jpg food/*.jpg
        sports/*.jpg screenshots/*.png diagrams_charts/*.png complex_scenes/*.jpg
        (optional: <image>.txt next to an image with a one-line note of what is really in it)

    python scripts\\run_category_eval.py --root C:\\eval_images --per-category 5

Outputs (results/category_eval/<run>/): records.jsonl (one JSON per image: category, file, sha256, concise, detailed, latency, tokens, peak VRAM),
review.md (a table with empty judgement columns), FAILURE_CASES_draft.md (an empty template per failure you record).
Everything is labelled ``actual_inference`` only when the real model ran; refused/failed runs produce no captions. Stays local: no image leaves the machine.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CATEGORIES = ["anime_illustrations", "human_photos", "animals", "architecture", "landscapes",
              "everyday_objects", "technology", "vehicles", "food", "sports", "screenshots",
              "diagrams_charts", "complex_scenes"]
CATEGORY_ALIASES = {
    "anime_illustrations": ("anime", "detailed_illustrations"),
    "human_photos": ("ordinary_photos",),
    "diagrams_charts": ("documents_charts",),
    "complex_scenes": ("complex_arrangements",),
    "everyday_objects": ("small_ambiguous_objects",),
}
DEFAULT_MODELS = {
    "smolvlm": "HuggingFaceTB/SmolVLM-Instruct",
    "qwen2.5-vl-3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen2.5-vl-7b": "Qwen/Qwen2.5-VL-7B-Instruct",
}
CAPTION_PROMPT = "Describe this image in one concise sentence."
DETAIL_PROMPT = ("Describe this image in detail. Mention only what you can actually see, including any visible text. "
                 "If something is small, blurry or unclear, say so instead of guessing.")
EXTS = (".jpg", ".jpeg", ".png", ".webp")


def collect(root: Path, per_category: int) -> List[Dict[str, Any]]:
    items = []
    for cat in CATEGORIES:
        for folder in (cat, *CATEGORY_ALIASES.get(cat, ())):
            d = root / folder
            files = sorted(p for p in d.glob("*") if p.suffix.lower() in EXTS) if d.is_dir() else []
            for p in files[:per_category]:
                note = p.with_suffix(".txt")
                items.append({"category": folder if folder != cat else cat, "path": p,
                              "note": note.read_text(encoding="utf-8").strip() if note.exists() else ""})
    return items


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--per-category", type=int, default=5)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--compare-all", action="store_true", help="Run the same images with SmolVLM, Qwen2.5-VL-3B, and Qwen2.5-VL-7B sequentially")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--allow-unquantized", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28)
    ap.add_argument("--caption-tokens", type=int, default=64)
    ap.add_argument("--detail-tokens", type=int, default=384)
    ap.add_argument("--run-name", default=time.strftime("run_%Y%m%d_%H%M%S"))
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "category_eval")
    a = ap.parse_args(argv)

    from PIL import Image
    from src.gpu_memory import MemoryMonitor, MemoryPolicy, MemoryPolicyError
    from src.model_registry import model_hardware_preflight
    from src.vision_models import HFLocalVLM
    from src.vision_types import VLMError

    items = collect(a.root, a.per_category)
    if not items:
        print(f"No images found under {a.root}. Expected sub-folders: {', '.join(CATEGORIES)}", file=sys.stderr)
        return 1
    out = a.out_dir / a.run_name
    out.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    model_ids = DEFAULT_MODELS if a.compare_all else {a.model: a.model}
    model_meta: Dict[str, Any] = {}
    status, err = "ok", None
    for model_key, model_id in model_ids.items():
        # SmolVLM's supported real baseline is unquantized bf16; retain the CLI
        # quantization choice for Qwen and single-model runs.
        quant = "none" if model_key == "smolvlm" and a.compare_all else a.quant
        vlm = HFLocalVLM(model_id, device=None, dtype=a.dtype, quantization=None if quant == "none" else quant,
                         max_pixels=a.max_pixels, require_quantization=not a.allow_unquantized)
        mon = MemoryMonitor()
        try:
            if vlm.device != "cuda" and not a.allow_cpu:
                raise MemoryPolicyError("CUDA is not available to PyTorch; refusing to run on CPU without --allow-cpu.")
            plumbing_weights = (Path(model_id) / "RANDOM_WEIGHTS_PLUMBING_ONLY.txt").exists() if Path(model_id).is_dir() else False
            preflight = ({"can_load": True, "status": "tiny random-weight plumbing fixture; no production hardware claim"}
                         if plumbing_weights else model_hardware_preflight(vlm, MemoryPolicy(), include_alternatives=False))
            if not preflight["can_load"]:
                status, err = "partial_or_unavailable", f"{model_key}: preflight refused: {preflight['reason']}"
                model_meta[model_key] = {"model_id": model_id, "status": "refused_before_inference",
                                         "preflight": preflight, "error": err}
                continue
            t0 = time.perf_counter()
            info = vlm.load()
            load_s = time.perf_counter() - t0
            for it in items:
                with Image.open(it["path"]) as im0:
                    img = im0.convert("RGB")
                sha = hashlib.sha256(it["path"].read_bytes()).hexdigest()
                rel_path = str(it["path"].relative_to(a.root))
                rec = next((r for r in rows if r["sha256"] == sha and r["relative_path"] == rel_path), None)
                if rec is None:
                    rec = {"category": it["category"], "file": it["path"].name, "width": img.width, "height": img.height,
                           "relative_path": rel_path, "sha256": sha, "ground_truth_note": it["note"], "model_outputs": {}}
                    rows.append(rec)
                output: Dict[str, Any] = {"model_id": model_id, "quantization": quant, "load_seconds": round(load_s, 2)}
                for label, prompt, n in (("concise", CAPTION_PROMPT, a.caption_tokens), ("detailed", DETAIL_PROMPT, a.detail_tokens)):
                    mon.reset_peak()
                    s = time.perf_counter()
                    try:
                        r = vlm.generate([img], prompt, max_tokens=n)
                        output[label] = {"text": r.text, "seconds": round(time.perf_counter() - s, 2), "output_tokens": r.output_tokens,
                                         "peak_vram_allocated_gb": mon.peaks()["peak_vram_allocated_gb"]}
                    except (VLMError, RuntimeError) as exc:
                        output[label] = {"error": f"{type(exc).__name__}: {str(exc)[:300]}"}
                rec["model_outputs"][model_key] = output
                print(f"[{model_key}][{it['category']}] {it['path'].name}: "
                      f"{output['concise'].get('text', output['concise'].get('error'))}")
            model_meta[model_key] = {"model_id": model_id, "quantization": quant, "load_info": info,
                                     "load_seconds": round(load_s, 2), "preflight": preflight, "status": "completed"}
        except (MemoryPolicyError, VLMError, RuntimeError) as exc:
            status, err = "partial_or_unavailable", f"{model_key}: {type(exc).__name__}: {exc}"
            model_meta[model_key] = {"model_id": model_id, "status": "unavailable", "error": err}
        finally:
            vlm.unload()
    all_actual = bool(rows) and all(k in r["model_outputs"] for r in rows for k in model_ids)
    random_weights = any((Path(model_id) / "RANDOM_WEIGHTS_PLUMBING_ONLY.txt").exists() for model_id in model_ids.values())
    any_actual = bool(rows) and any(r["model_outputs"] for r in rows)
    kind = ("unavailable" if not any_actual else "plumbing_test_random_weights" if random_weights else
            "actual_inference" if all_actual else "partial_actual_inference")
    meta = {"run": a.run_name, "result_kind": kind, "status": status, "error": err,
            "models": model_meta, "comparison_models": list(model_ids),
            "identical_image_set_sha256": sorted(r["sha256"] for r in rows),
            "n_images": len(rows), "categories": sorted({r["category"] for r in rows}), "command_line": " ".join(sys.argv),
            "note": "No automatic scores. Use the structured human annotation fields in review.md; do not treat missing annotations as zero."}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with open(out / "records.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = [f"# Review sheet - {a.run_name}", "", f"Models `{', '.join(model_ids)}`; result kind: **{meta['result_kind']}**. Annotate each model against the same original image.", "",
          "For each output record factual accuracy, object recognition, actions, attributes, spatial relations, scene/background, OCR, hallucinations, omissions, and an overall paired preference. Use `NA` when not applicable and `uncertain` when evidence is unclear.", "",
          "| category | file | model | concise caption | factual accuracy (0-2) | objects (0-2) | actions (0-2) | attributes (0-2) | relations (0-2) | scene (0-2) | OCR (0-2/NA) | hallucinations | important omissions | preference / notes |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for model_key, output in r["model_outputs"].items():
            c = output["concise"].get("text", "ERROR: " + str(output["concise"].get("error"))).replace("|", "/").replace("\n", " ")
            md.append(f"| {r['category']} | {r['file']} | {model_key} | {c} | | | | | | | | | | |")
    (out / "review.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (out / "FAILURE_CASES_draft.md").write_text(
        "# Failure cases (draft - copy confirmed ones into docs/FAILURE_CASES.md)\n\n"
        "## Case N\n- category:\n- file / sha256:\n- what the model said:\n- what is actually there:\n- failure type (hallucinated object / wrong count / wrong text / missed small object / "
        "wrong attribute / other):\n- reproducible with greedy decoding? (rerun):\n- would a verifier / enhancement plausibly help? (hypothesis only):\n", encoding="utf-8")
    print(f"\nstatus: {status}  images: {len(rows)}  saved to {out}")
    if err:
        print("ERROR:", err)
    return 0 if status == "ok" and all_actual else 2


if __name__ == "__main__":
    raise SystemExit(main())
