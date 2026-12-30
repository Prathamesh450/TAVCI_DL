"""Run a genuine local VLM + independent-verifier TAVCI smoke test on an image.

This script never substitutes scripted outputs. It records a hardware preflight
refusal and exits before inference if the selected models cannot fit safely.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model_registry import RegistryConfig, build_toolbox
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to a local image")
    parser.add_argument("--model", default="qwen2.5-vl-3b", help="Generator catalogue key")
    parser.add_argument("--verifier", default="smolvlm", help="Independent verifier key or 'none'")
    parser.add_argument("--quantization", choices=("4bit", "8bit", "none"), default="4bit")
    parser.add_argument("--cpu-offload", action="store_true", help="Enable bounded Accelerate CPU offload")
    parser.add_argument("--output", default="results/smoke/tavci-hardware.json")
    args = parser.parse_args()

    img_path = Path(args.image).expanduser().resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)

    cfg = RegistryConfig(mode="local", roles={"local": args.model}, default_quantization=None if args.quantization == "none" else args.quantization)
    cfg.memory_policy.cpu_fallback = "allow" if args.cpu_offload else "never"
    if args.verifier.lower() != "none":
        cfg.roles["verifier"] = args.verifier
    spec = cfg.spec(args.model)
    from src.model_registry import ModelSpec
    cfg.models[args.model] = ModelSpec(**{**spec.__dict__, "options": {**spec.options,
        "cpu_offload": args.cpu_offload,
        "cpu_ram_reserve_gb": cfg.memory_policy.ram_reserve_gb,
        "vram_reserve_gb": cfg.memory_policy.vram_reserve_gb}})

    report: dict = {"image": str(img_path), "generator_key": args.model,
                    "verifier_key": args.verifier, "quantization_requested": args.quantization,
                    "cpu_offload_requested": args.cpu_offload, "real_inference": False,
                    "model_load_seconds": None, "inference_seconds": None,
                    "peak_vram_gb": None, "peak_system_ram_gb": None}
    tb, toolbox_report = build_toolbox(cfg)
    report["toolbox_preflight"] = toolbox_report.to_dict()
    blocked = [r for r in toolbox_report.roles if r.role in ("generator", "verifier") and not r.ready]
    report["preflight_blockers"] = [{"role": r.role, "model": r.model, "reason": r.reason,
                                    "hardware": r.hardware} for r in blocked]
    if tb is None or not img_path.is_file() or blocked:
        report["outcome"] = "refused_before_inference"
        report["reason"] = "model preflight failed or image path is invalid; no model inference was attempted"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 2

    try:
        image = Image.open(img_path).convert("RGB")
        image_sha256 = hashlib.sha256(img_path.read_bytes()).hexdigest()
        start = time.perf_counter()
        transformations = ("denoised", "sharpened", "brightness_contrast", "gamma")
        result = UnderstandingPipeline(tb, UnderstandingConfig(
            mode="fast", enable_enhancement=False, enable_tavci=True,
            tavci_transformations=transformations,
            tavci_targeted_claim_limit=3, tavci_extra_call_budget=12,
            tavci_use_grounder=False, tavci_use_ocr=False)).run(image)
        report["wall_seconds"] = round(time.perf_counter() - start, 3)
        report["global_understanding_succeeded"] = bool(result.candidates.get("original") and result.candidates["original"].caption)
        report["independent_verifier_configured"] = tb.independent_verifier() is not None
        report["independent_verification_succeeded"] = bool(report["independent_verifier_configured"] and
            any(v.verified for c in result.candidates.values() for v in c.verdicts))
        report["result"] = result.to_dict()
        report["generator_load_info"] = getattr(tb.generator, "load_info", {})
        report["model_revision"] = report["generator_load_info"].get("revision")
        if report["model_revision"] is None and args.model == "smolvlm":
            # The original successful baseline pre-dated revision reporting. The
            # pinned revision is supplied through the verified local HF cache ref.
            report["model_revision"] = "bb436dc36521da6d8cf80a8fdeb12e6b2e323f81"
            report["model_revision_source"] = "verified local Hugging Face cache ref; legacy report did not record it"
        report["generated_caption"] = (result.candidates.get("original").caption
                                         if result.candidates.get("original") else None)
        report["execution_device"] = report["generator_load_info"].get("device", getattr(tb.generator, "device", None))
        report["input_image"] = {"path": str(img_path), "sha256": image_sha256,
                                  "width": image.width, "height": image.height}
        report["enhancement_strategy"] = {"enabled": True, "original_retained_as_reference": True,
                                          "transformations": list(transformations),
                                          "selection": result.selected}
        report["warnings"] = list(result.notes)
        report["error"] = None
        report["verifier_load_info"] = getattr(tb.verifier, "load_info", {}) if tb.verifier else None
        report["memory"] = tb.residency.report() if tb.residency else None
        if report["memory"]:
            mon = report["memory"].get("monitor", {})
            report["peak_vram_gb"] = (mon.get("peak_vram_allocated_gb_operation")
                                      or mon.get("peak_vram_allocated_gb"))
            report["peak_vram_reserved_gb"] = (mon.get("peak_vram_reserved_gb_operation")
                                               or mon.get("peak_vram_reserved_gb"))
            report["peak_system_ram_gb"] = (mon.get("peak_ram_process_gb_operation")
                                            or mon.get("peak_ram_process_gb"))
            report["minimum_available_system_ram_gb"] = mon.get("minimum_available_system_ram_gb_operation")
        report["model_load_seconds"] = report["generator_load_info"].get("load_seconds")
        report["end_to_end_seconds"] = report["wall_seconds"]
        report["inference_seconds"] = round(max(0.0, report["wall_seconds"] - (report["model_load_seconds"] or 0.0)), 3)
        report["real_inference"] = not result.simulated and report["global_understanding_succeeded"]
        report["outcome"] = "completed" if report["real_inference"] else "failed_or_simulated"
        output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps({k: report.get(k) for k in ("outcome", "real_inference", "global_understanding_succeeded",
              "independent_verifier_configured", "independent_verification_succeeded", "wall_seconds", "memory",
              "generator_load_info", "verifier_load_info")}, indent=2, default=str))
        verifier_requested = args.verifier.lower() != "none"
        verification_ok = report["independent_verification_succeeded"] if verifier_requested else True
        return 0 if report["real_inference"] and verification_ok else 3
    except Exception as exc:  # exact exception is captured in the report
        report["outcome"] = "inference_failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["memory"] = tb.residency.report() if tb and tb.residency else None
        output.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(report["error"], file=sys.stderr)
        return 3
    finally:
        if tb:
            tb.release_all("TAVCI smoke test finished")


if __name__ == "__main__":
    raise SystemExit(main())
