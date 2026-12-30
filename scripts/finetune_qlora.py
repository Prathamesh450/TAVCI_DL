#!/usr/bin/env python
"""LoRA/QLoRA fine-tuning scaffold for Qwen2.5-VL. NOT RUN ANYWHERE. Gated on a measured baseline. See docs/FINETUNING_PLAN.md.

    python scripts/finetune_qlora.py --data train.jsonl --image-root data_ft/ --check            # validate the dataset only
    python scripts/finetune_qlora.py --data train.jsonl --image-root data_ft/ --dry-run           # print the plan + gate status
    python scripts/finetune_qlora.py ... --execute --accept-untested                              # only after the gate passes

The training body below has NEVER been executed (no GPU/weights in the sandbox); expect to debug it on first use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.finetune_prep import baseline_gate, validate_jsonl  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "finetune" / "adapter")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-pixels", type=int, default=401408, help="smaller than inference: training activations need VRAM headroom")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--accept-untested", action="store_true")
    ap.add_argument("--min-failure-cases", type=int, default=5)
    a = ap.parse_args(argv)

    rep = validate_jsonl(a.data, a.image_root)
    print(json.dumps(rep, indent=2))
    if a.check:
        return 0 if rep["ok"] else 1
    allowed, why = baseline_gate(ROOT, a.min_failure_cases)
    plan = {"model": a.model, "method": "QLoRA (4-bit nf4 base, LoRA adapters on attention+MLP of the language model; vision tower frozen)",
            "rank": a.rank, "epochs": a.epochs, "lr": a.lr, "max_pixels": a.max_pixels, "out": str(a.out), "gate_passed": allowed, "gate_blockers": why}
    print(json.dumps(plan, indent=2))
    if a.dry_run or not a.execute:
        return 0
    if not allowed:
        print("REFUSED: the baseline gate has not passed (see gate_blockers).", file=sys.stderr)
        return 2
    if not rep["ok"]:
        print("REFUSED: dataset validation failed.", file=sys.stderr)
        return 2
    if not a.accept_untested:
        print("REFUSED: this training code has never been run; pass --accept-untested to proceed anyway.", file=sys.stderr)
        return 2
    return train(a)


def train(a) -> int:  # pragma: no cover - UNTESTED: needs GPU + weights + peft
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    proc = AutoProcessor.from_pretrained(a.model)
    proc.image_processor.size = {"shortest_edge": 256 * 28 * 28 // 4, "longest_edge": a.max_pixels}
    model = AutoModelForImageTextToText.from_pretrained(a.model, quantization_config=bnb, device_map={"": 0}, dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                     target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    recs = [json.loads(x) for x in a.data.read_text(encoding="utf-8").splitlines() if x.strip()]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    model.train()
    steps = int(len(recs) * a.epochs)
    for step in range(steps):
        r = recs[step % len(recs)]
        img = Image.open(a.image_root / r["image"]).convert("RGB")
        msgs = [{"role": m["role"], "content": ([{"type": "image"}, {"type": "text", "text": m["content"]}] if i == 0 else [{"type": "text", "text": m["content"]}])}
                for i, m in enumerate(r["messages"])]
        prompt_len = len(proc(text=[proc.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)], images=[img], return_tensors="pt")["input_ids"][0])
        full = proc(text=[proc.apply_chat_template(msgs, tokenize=False)], images=[img], return_tensors="pt").to(model.device)
        labels = full["input_ids"].clone()
        labels[:, :prompt_len] = -100                                   # loss on the assistant answer only
        loss = model(**full, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        if step % 10 == 0:
            print(f"step {step}/{steps} loss {loss.item():.4f}")
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
