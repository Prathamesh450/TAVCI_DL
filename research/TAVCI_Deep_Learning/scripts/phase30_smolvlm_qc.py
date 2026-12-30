"""Run a second, local VLM on Phase 30 uncertain/repeat/random QC claims."""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import psutil
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.TAVCI_Deep_Learning.data import read_jsonl


MODEL_ID = "HuggingFaceTB/SmolVLM-Instruct"
OWNER_ID = "CS24B1046"
LABELS = {"correct", "incorrect", "uncertain", "not_assessable"}
PROMPT = (
    "Look at the image and judge this claim from visible content only. Do not use filenames, "
    "captions, detectors, outside knowledge, or prior labels. If every part is visibly true, use "
    "correct. If the image visibly contradicts it, use incorrect. If evidence is ambiguous, use "
    "uncertain. If the wording has no clear visual meaning, use not_assessable.\n"
    "Claim: {claim}\nReply in exactly two lines. Line 1 must be exactly one word from: "
    "correct, incorrect, uncertain, not_assessable. Line 2 must begin with 'Evidence:' and give "
    "one brief visible reason."
)


def revision_for(model_id: str) -> str:
    from huggingface_hub import try_to_load_from_cache
    from huggingface_hub.constants import HF_HUB_CACHE
    local_model = resolve_model_path(model_id)
    if local_model is not None:
        return local_model.name
    path = try_to_load_from_cache(model_id, "config.json", revision="main")
    return Path(path).parent.name if isinstance(path, (str, Path)) else "local_snapshot_unknown"


def resolve_model_path(model_id: str) -> Path | None:
    from huggingface_hub.constants import HF_HUB_CACHE
    explicit = Path(model_id)
    if explicit.is_dir():
        return explicit.resolve()
    cache_dir = Path(HF_HUB_CACHE) / ("models--" + model_id.replace("/", "--"))
    snapshots = cache_dir / "snapshots"
    if snapshots.is_dir():
        available = sorted((path for path in snapshots.iterdir() if path.is_dir()), key=lambda p: p.name)
        if available:
            return available[-1].resolve()
    return None


def select_rows(batch: list[dict], primary_annotations: list[dict], *, seed: int, random_count: int) -> list[dict]:
    ann = {str(row["review_item_id"]): row for row in primary_annotations}
    by_id = {str(row["review_item_id"]): row for row in batch}
    uncertain_ids = {key for key, row in ann.items() if row["label"] == "uncertain"}
    repeats = [row for row in batch if row.get("repeat_parent_review_item_id")]
    primary = [row for row in batch if not row.get("repeat_parent_review_item_id")]
    random.Random(seed).shuffle(primary)
    random_ids = {str(row["review_item_id"]) for row in primary[:random_count]}
    selected_ids = uncertain_ids | random_ids | {str(row["review_item_id"]) for row in repeats}
    selected = [dict(by_id[key]) for key in selected_ids]
    random.Random(seed + 1).shuffle(selected)
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--primary-annotations", type=Path, required=True,
                        help="Used only to select uncertain primary items; labels are not passed to the VLM.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--seed", type=int, default=3031)
    parser.add_argument("--random-count", type=int, default=30)
    parser.add_argument("--required-ram-gib", type=float, default=2.0)
    parser.add_argument("--required-vram-gib", type=float, default=3.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    batch = read_jsonl(args.batch)
    primary_annotations = [row for row in read_jsonl(args.primary_annotations)
                           if not row.get("repeat_parent_review_item_id")]
    selected = select_rows(batch, primary_annotations, seed=args.seed, random_count=args.random_count)
    model_slug = "qwen25vl3b" if args.model_id.casefold().startswith("qwen/") else "smolvlm"
    annotator_id = f"ai_visual_annotator_phase30_{model_slug}_qc"
    if not torch.cuda.is_available():
        parser.error("SmolVLM QC requires CUDA; CPU fallback is disabled")
    ram = psutil.virtual_memory().available / 1024**3
    free_vram, total_vram = torch.cuda.mem_get_info()
    vram = free_vram / 1024**3
    gate = {"available_ram_gib": round(ram, 3), "required_ram_gib": args.required_ram_gib,
            "free_vram_gib": round(vram, 3), "required_vram_gib": args.required_vram_gib,
            "total_vram_gib": round(total_vram / 1024**3, 3)}
    if ram < args.required_ram_gib or vram < args.required_vram_gib:
        parser.error("SmolVLM QC resource gate refused model load: " + json.dumps(gate))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved: dict[str, dict] = {}
    if args.resume and args.output.is_file():
        saved = {str(row["review_item_id"]): row for row in read_jsonl(args.output)}

    from transformers import AutoModelForImageTextToText, AutoProcessor
    model_revision = revision_for(args.model_id)
    model_path = resolve_model_path(args.model_id) or args.model_id
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.float16, low_cpu_mem_usage=True).to("cuda").eval()
    started = time.time()
    for index, row in enumerate(selected, 1):
        item_id = str(row["review_item_id"])
        if item_id in saved:
            continue
        image_path = Path(row["review_image_path"])
        if not image_path.is_file():
            response = {"label": "not_assessable", "evidence_description": "Original review image is unavailable."}
            raw = ""
        else:
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "text", "text": PROMPT.format(claim=row["claim_text"])}]}]
            prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=prompt, images=image, return_tensors="pt")
            inputs = {key: value.to("cuda") if hasattr(value, "to") else value for key, value in inputs.items()}
            generated = model.generate(**inputs, max_new_tokens=140, do_sample=False)
            prompt_tokens = inputs["input_ids"].shape[1]
            raw = processor.batch_decode(generated[:, prompt_tokens:], skip_special_tokens=True)[0].strip()
            lines = [line.strip() for line in raw.splitlines() if line.strip()]
            first = lines[0].casefold() if lines else ""
            first = re.sub(r"^(label|decision)\s*[:\-]\s*", "", first).strip(" .!`*\t")
            aliases = {"yes": "correct", "true": "correct", "supported": "correct",
                       "no": "incorrect", "false": "incorrect", "contradicted": "incorrect"}
            first = aliases.get(first, first)
            label = first if first in LABELS else ""
            evidence = ""
            for line in lines[1:]:
                if line.casefold().startswith("evidence:"):
                    evidence = line.split(":", 1)[1].strip()
                    break
            if label and not evidence:
                evidence = "The second model returned a label without a separate evidence sentence."
            if label in LABELS and evidence:
                response = {"label": label, "evidence_description": evidence}
            else:
                response = {"label": "uncertain", "evidence_description":
                            "The VLM did not return a usable structured visual judgment; recorded as uncertain."}
        saved[item_id] = {
            "schema": "tavci-phase30-independent-vlm-qc-v1",
            "review_item_id": item_id,
            "repeat_parent_review_item_id": row.get("repeat_parent_review_item_id"),
            "source_image_id": str(row["source_image_id"]), "claim_id": str(row["claim_id"]),
            "label": str(response["label"]).casefold(), "label_source": annotator_id,
            "annotator_id": annotator_id, "project_owner_id": OWNER_ID,
            "visual_model_id": args.model_id, "visual_model_revision": model_revision,
            "method": "independent local VLM; original image and claim only; primary labels not supplied",
            "evidence_description": str(response["evidence_description"]).strip(),
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest(),
            "raw_model_response": raw,
            "reviewed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        ordered = [saved[str(item["review_item_id"])] for item in selected
                   if str(item["review_item_id"]) in saved]
        args.output.write_text("".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
                                          for item in ordered), encoding="utf-8")
        elapsed = time.time() - started
        progress = {"selected": len(selected), "completed": len(ordered), "current_review_item_id": item_id,
                    "elapsed_seconds": round(elapsed, 1),
                    "eta_seconds": round(elapsed / max(1, len(ordered)) * (len(selected) - len(ordered)), 1),
                    "resource_gate": gate, "model_id": args.model_id, "model_revision": model_revision}
        print(json.dumps(progress), flush=True)
    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print(json.dumps({"status": "complete", "selected": len(selected), "saved": len(saved),
                      "output": str(args.output), "resource_gate": gate,
                      "model_id": args.model_id, "model_revision": model_revision}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
