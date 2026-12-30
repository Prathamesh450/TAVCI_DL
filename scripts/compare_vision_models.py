#!/usr/bin/env python
"""Compare five systems on one test set, honestly.

  A  BLIP caption only                          (the original project's baseline)
  B  best local open-weight VLM, raw output      (no verification)
  C  hosted VLM comparison                      (disabled; active project is local-only)
  D  multi-model claim verification              (generator + independent verifier + detector; no enhancement)
  E  full system                                  (D + enhancement-aware candidates, evidence-based selection)

A system that cannot run in this environment is reported as ``not_run`` with the exact reason and what to configure;
no numbers are ever invented for it. ``--simulate`` swaps in scripted test doubles to exercise the plumbing: its output
goes to ``results/SIMULATED_<run>/`` and every file says so. Never cite simulated numbers.

Data
----
* ``--dataset flickr8k`` (local): ground truth for CHAIR is WEAK (objects mentioned in the 5 human references), which
  OVER-estimates hallucination. The report says so.
* ``--manifest file.jsonl``: your own annotated set; one JSON per line:
  {"id", "image", "task": "caption"|"vqa", "question", "answers": [...], "objects": ["dog", ...], "references": [...]}.
  ``objects`` (COCO class names) gives a STRONG ground truth. ``scripts/export_public_subset.py`` builds such files on a
  machine that can reach the public datasets.

    python scripts/compare_vision_models.py --dataset flickr8k --num 50 --systems A,B,D,E
    python scripts/compare_vision_models.py --manifest data/eval/coco_subset.jsonl --degrade noise
    python scripts/compare_vision_models.py --simulate --num 6            # plumbing check only
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CAPTIONS_DIR, IMAGES_DIR, RESULTS_DIR  # noqa: E402
from src import evaluation as ev  # noqa: E402
from src.image_degradation import degrade  # noqa: E402
from src.model_registry import RegistryConfig, build_toolbox, config_from_env, requirements_for  # noqa: E402
from src.reporting import hardware_info, md_table  # noqa: E402
from src.stubs import ScriptedGrounder, ScriptedVLM, describe_pixels  # noqa: E402
from src.toolbox import Toolbox  # noqa: E402
from src.understanding_pipeline import GLOBAL_PROMPT, UnderstandingConfig, UnderstandingPipeline  # noqa: E402
from src.usage import UsageTracker  # noqa: E402
from src.vision_metrics import (anls, bootstrap_ci, chair, exact_match, mentioned_classes, paired_bootstrap,  # noqa: E402
                                relaxed_correct, unavailable_metrics, weak_ground_truth)

SYSTEM_NAMES = {"A": "BLIP caption only", "B": "local VLM (raw)", "C": "hosted VLM (disabled: local-only policy)",
                "D": "multi-model claim verification", "E": "full system (verification + enhancement-aware)"}


@dataclass
class Item:
    id: str
    image_path: Path
    task: str = "caption"
    question: str = ""
    answers: List[str] = field(default_factory=list)
    objects: Optional[List[str]] = None          # strong GT (COCO class names) when annotated
    references: List[str] = field(default_factory=list)


@dataclass
class Output:
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


class NotRun(Exception):
    pass


# --------------------------------------------------------------------------- #
def load_items(args) -> List[Item]:
    if args.manifest:
        items = []
        for line in Path(args.manifest).read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                items.append(Item(str(d["id"]), (Path(args.manifest).parent / d["image"]).resolve(), d.get("task", "caption"),
                                  d.get("question", ""), list(d.get("answers", [])), d.get("objects"), list(d.get("references", []))))
        return items[: args.num] if args.num else items
    samples = ev.subsample(ev.load_flickr8k(args.captions_dir, args.images_dir, args.split), args.num, args.seed)
    return [Item(s.image_id, s.image_path, references=list(s.references)) for s in samples]


# --------------------------------------------------------------------------- #
def simulated_toolbox(usage: UsageTracker) -> Toolbox:
    gen = ScriptedVLM("scripted-generator", "scripted-a", rules=[(r"Describe this image", lambda ims, p: describe_pixels(ims[0]) + ".")])
    ver = ScriptedVLM("scripted-verifier", "scripted-b", default="unclear")
    return Toolbox(generator=gen, verifier=ver, grounder=ScriptedGrounder([]), usage=usage)


def real_toolbox(cfg: RegistryConfig, usage: UsageTracker) -> Toolbox:
    tb, rep = build_toolbox(cfg, usage)
    if tb is None:
        raise NotRun("; ".join(rep.messages) or "no generator configured. Needs: " + " | ".join(requirements_for(cfg.mode, cfg)))
    ok, why = tb.generator.available()
    if not ok:
        raise NotRun(why)
    if tb.generator.remote:
        raise NotRun("hosted inference is disabled by the active local-only policy")
    return tb


def build_system(name: str, args, usage: UsageTracker) -> Callable[[Image.Image, Item], Output]:
    if args.simulate:
        tb = simulated_toolbox(usage)
    else:
        env = config_from_env()
        if name == "A":
            tb = real_toolbox(RegistryConfig(mode="baseline"), usage)
        elif name == "B":
            env.mode = "local"
            tb = real_toolbox(env, usage)
        elif name == "C":
            raise NotRun("hosted comparison system C is disabled; no cloud request will be made")
        else:
            env.mode = args.stack
            tb = real_toolbox(env, usage)

    def raw(img: Image.Image, it: Item) -> Output:
        prompt = it.question if it.task == "vqa" else GLOBAL_PROMPT
        r = tb.call(tb.generator, [img], prompt + (" Answer briefly." if it.task == "vqa" else ""), stage="raw", max_tokens=300, temperature=0.0)
        return Output(r.text.strip(), {"simulated": r.simulated})

    if name == "A":
        def a(img, it):
            if it.task == "vqa":
                return Output("", {"unsupported": "BLIP cannot answer questions"})
            return raw(img, it)
        return a
    if name in ("B", "C"):
        return raw
    pipe = UnderstandingPipeline(tb, UnderstandingConfig(mode=args.mode, formats=("detailed",), enable_enhancement=(name == "E")))

    def full(img: Image.Image, it: Item) -> Output:
        if it.task == "vqa":
            o = raw(img, it)
            o.meta["note"] = "claim verification is not applied to question answering"
            return o
        r = pipe.run(img)
        if not r.candidates.get("original") or not r.candidates["original"].caption:
            raise RuntimeError("the generator produced no caption: " + "; ".join(r.notes[-3:]))
        led = r.ledger
        return Output(r.outputs["detailed"], {"selected": r.selected, "abstained": r.abstained, "n_claims": led["n_claims"],
                                              "unsupported_fraction": led["unsupported_fraction"],
                                              "unverified_fraction": led["unverified_fraction"], "simulated": r.simulated})
    return full


# --------------------------------------------------------------------------- #
def score_item(it: Item, out: Output) -> Dict[str, Any]:
    if it.task == "vqa":
        gold = it.answers or [""]
        return {"em": float(any(exact_match(out.text, g) for g in gold)), "anls": anls(out.text, gold),
                "relaxed": float(any(relaxed_correct(out.text, g) for g in gold))}
    gt = set(it.objects) if it.objects is not None else weak_ground_truth(it.references)
    r = chair([out.text], [gt])
    return {"n_mentions": r["n_mentions"], "n_hall": r["n_hallucinated_mentions"], "has_hall": float(r["n_hallucinated_mentions"] > 0),
            "recall_hits": len(gt & set(mentioned_classes(out.text, True))), "n_gt": len(gt), "words": len(out.text.split()),
            "gt_kind": "strong:annotated-objects" if it.objects is not None else "weak:reference-captions"}


def summarise(rows: List[Dict[str, Any]], outs: List[Dict[str, Any]]) -> Dict[str, Any]:
    cap = [r for r in rows if "n_mentions" in r]
    s: Dict[str, Any] = {"n_items": len(rows)}
    if cap:
        nm, nh = sum(r["n_mentions"] for r in cap), sum(r["n_hall"] for r in cap)
        ng, nhit = sum(r["n_gt"] for r in cap), sum(r["recall_hits"] for r in cap)
        s.update(chair_i=nh / nm if nm else None, chair_s=float(np.mean([r["has_hall"] for r in cap])),
                 chair_s_ci=bootstrap_ci([r["has_hall"] for r in cap])[1:], object_recall=nhit / ng if ng else None,
                 mean_words=float(np.mean([r["words"] for r in cap])), gt_kind=cap[0]["gt_kind"])
    vq = [r for r in rows if "em" in r]
    if vq:
        s.update(em=float(np.mean([r["em"] for r in vq])), anls=float(np.mean([r["anls"] for r in vq])), relaxed=float(np.mean([r["relaxed"] for r in vq])))
    ab = [o.get("abstained") for o in outs if "abstained" in o]
    if ab:
        s["abstain_rate"] = float(np.mean(ab))
        s["mean_unsupported_fraction"] = float(np.mean([o["unsupported_fraction"] for o in outs if "unsupported_fraction" in o]))
        s["mean_unverified_fraction"] = float(np.mean([o["unverified_fraction"] for o in outs if "unverified_fraction" in o]))
        s["enhanced_selected_rate"] = float(np.mean([o.get("selected", "original") != "original" for o in outs if "selected" in o]))
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="flickr8k", choices=["flickr8k"])
    ap.add_argument("--manifest")
    ap.add_argument("--split", default="test")
    ap.add_argument("--num", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--systems", default="A,B,D,E")
    ap.add_argument("--stack", default="local", choices=["local"], help="local model stack used by D and E")
    ap.add_argument("--mode", default="balanced", choices=["fast", "balanced", "deep"])
    ap.add_argument("--degrade", choices=["noise", "blur", "motion_blur", "low_light", "low_contrast", "jpeg", "low_resolution", "occlusion"])
    ap.add_argument("--max-calls", type=int, default=None, help="hard cap on model calls per system")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--simulate", action="store_true", help="scripted test doubles: PLUMBING ONLY, results are meaningless")
    ap.add_argument("--run-name", default="vision_comparison")
    ap.add_argument("--captions-dir", type=Path, default=CAPTIONS_DIR)
    ap.add_argument("--images-dir", type=Path, default=IMAGES_DIR)
    ap.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()

    items = load_items(args)
    if not items:
        sys.exit("No items. Run scripts/prepare_dataset.py or pass --manifest.")
    out_dir = args.results_dir / (("SIMULATED_" if args.simulate else "") + args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    banner = "SIMULATED: scripted test doubles, plumbing check only, NOT a result.\n" if args.simulate else ""
    summary: Dict[str, Any] = {"simulated": args.simulate, "date": dt.date.today().isoformat(), "n_items": len(items), "degradation": args.degrade,
                               "hardware": hardware_info(), "systems": {}, "unavailable_metrics": unavailable_metrics(),
                               "protocol": {"stack": args.stack, "mode": args.mode, "seed": args.seed,
                                            "note": "CHAIR with weak ground truth over-estimates hallucination" if not args.manifest else
                                                    "CHAIR uses manifest-provided ground truth where 'objects' is given"}}
    per_item: Dict[str, List[Dict[str, Any]]] = {}
    for name in [s.strip().upper() for s in args.systems.split(",") if s.strip()]:
        usage = UsageTracker(args.max_calls, args.max_cost_usd)
        try:
            runner = build_system(name, args, usage)
        except NotRun as e:
            summary["systems"][name] = {"name": SYSTEM_NAMES[name], "status": "not_run", "reason": str(e)}
            print(f"[{name}] not run: {e}")
            continue
        rows, outs, jl = [], [], []
        t0 = time.perf_counter()
        status, err = "ok", ""
        for i, it in enumerate(items):
            try:
                img = Image.open(it.image_path).convert("RGB")
                if args.degrade:
                    img = degrade(img, args.degrade, seed=args.seed + i)
                o = runner(img, it)
            except Exception as e:  # noqa: BLE001
                if i == 0:
                    status, err = "not_run", f"{type(e).__name__}: {e}"
                    break
                status, err = "partial", f"stopped at item {i}: {type(e).__name__}: {e}"
                break
            rows.append(score_item(it, o))
            outs.append(o.meta)
            jl.append({"id": it.id, "text": o.text, "meta": o.meta, "scores": rows[-1]})
            print(f"[{name}] {i + 1}/{len(items)} {it.id}: {o.text[:80]!r}")
        if status == "not_run":
            summary["systems"][name] = {"name": SYSTEM_NAMES[name], "status": status, "reason": err}
            print(f"[{name}] not run: {err}")
            continue
        wall = time.perf_counter() - t0
        u = usage.summary()
        summary["systems"][name] = {"name": SYSTEM_NAMES[name], "status": status, "error": err, "metrics": summarise(rows, outs),
                                    "latency_s_per_item": wall / max(len(rows), 1), "usage": u, "simulated": args.simulate or u["any_simulated"]}
        per_item[name] = rows
        (out_dir / f"items_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in jl))
    # paired comparisons (hallucination indicator), only when both systems ran on the same items
    pairs = {}
    for a, b in (("D", "B"), ("D", "C"), ("E", "D"), ("D", "A")):
        if a in per_item and b in per_item and len(per_item[a]) == len(per_item[b]):
            xa = [r["has_hall"] for r in per_item[a] if "has_hall" in r]
            xb = [r["has_hall"] for r in per_item[b] if "has_hall" in r]
            if xa and len(xa) == len(xb):
                pairs[f"{a}_minus_{b}_hallucination_rate"] = paired_bootstrap(xa, xb)
    summary["paired_hallucination_comparisons"] = pairs
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    rows_md = []
    for n, s in summary["systems"].items():
        m = s.get("metrics", {})
        rows_md.append([n, s["name"], s["status"], m.get("chair_i"), m.get("chair_s"), m.get("object_recall"), m.get("abstain_rate"),
                        s.get("latency_s_per_item"), (s.get("usage") or {}).get("model_calls"), (s.get("usage") or {}).get("total_cost_usd")])
    md = banner + f"# Vision model comparison ({len(items)} items)\n\n" + md_table(
        ["sys", "name", "status", "CHAIR_i", "CHAIR_s", "obj. recall", "abstain", "s/item", "calls", "cost USD"], rows_md)
    md += "\n\n`not_run` systems have NO numbers by design. Reasons:\n" + "\n".join(
        f"- {n}: {s.get('reason')}" for n, s in summary["systems"].items() if s["status"] == "not_run")
    md += "\n\nCHAIR ground truth: " + summary["protocol"]["note"] + ". No claim of superiority over any model is made by this report."
    (out_dir / "summary.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
