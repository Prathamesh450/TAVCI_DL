#!/usr/bin/env python
"""Run a consented, pinned TAVCI job inside a manually selected Kaggle GPU session."""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cloud_jobs import (CloudJobError, expected_result_binding, make_result_archive, read_images_from_job,
                            read_job_archive)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def runtime_info() -> Dict[str, Any]:
    import psutil
    import torch
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage("/kaggle/working" if Path("/kaggle/working").exists() else ROOT)
    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        gpu = {"name": props.name, "total_vram_bytes": int(props.total_memory),
               "free_vram_bytes": int(free), "runtime_total_vram_bytes": int(total),
               "compute_capability": list(torch.cuda.get_device_capability(0)), "device_count": torch.cuda.device_count()}
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda": torch.version.cuda, "cuda_available": bool(torch.cuda.is_available()),
            "gpu": gpu, "system_ram_total_bytes": int(vm.total), "system_ram_available_bytes": int(vm.available),
            "disk_total_bytes": int(disk.total), "disk_free_bytes": int(disk.free)}


def _model_spec(key: str, *, quantization: str, verifier: bool = False):
    from src.model_registry import CATALOG, ModelSpec
    source = CATALOG[key]
    options = dict(source.options)
    options.update(device="cuda", dtype="auto", quantization=("none" if verifier else quantization),
                   require_quantization=True, cpu_offload=False)
    return ModelSpec(**{**source.__dict__, "options": options})


def run_job(job_zip: Path, output_zip: Path, *, free_gpu_quota_confirmed: bool = False) -> Dict[str, Any]:
    manifest, image_members = read_job_archive(job_zip)
    if not free_gpu_quota_confirmed:
        raise CloudJobError("check the Kaggle account's remaining free GPU quota, then explicitly confirm before running")
    if os.environ.get("TAVCI_KAGGLE_FREE_GPU_CONFIRMED") != "1":
        raise CloudJobError("set TAVCI_KAGGLE_FREE_GPU_CONFIRMED=1 only after checking the free quota and choosing Kaggle's free GPU")
    binding = expected_result_binding(manifest)
    result: Dict[str, Any] = {"schema_version": "1.0", "execution_target": "kaggle_batch", **binding,
                              "status": "preflight_failed", "started_at_utc": utc_now(), "finished_at_utc": None,
                              "runtime": {}, "toolbox_preflight": None, "image_results": []}
    started = time.perf_counter()
    tb = None
    records = list(read_images_from_job(manifest, image_members))
    g = manifest["generator"]
    v = manifest["verifier"]
    provenance_base = {"model_key": g["model_key"], "model_id": g["model_id"],
                       "requested_revision": g["revision"], "quantization_requested": g["quantization"],
                       "verifier_key": v["model_key"], "verifier_revision_requested": v["revision"],
                       "resolved_revision": None, "load_info": None, "verifier_load_info": None}
    try:
        import torch
        result["runtime"] = runtime_info()
        if not torch.cuda.is_available():
            raise CloudJobError("Kaggle GPU accelerator is not active; no model weights were loaded")
        cfg = None
        from src.gpu_memory import MemoryPolicy
        from src.model_registry import RegistryConfig, build_toolbox
        cfg = RegistryConfig(mode="local", roles={"generator": g["model_key"]}, default_quantization=None,
                             strict_quantization=True, manage_memory=True)
        cfg.models[g["model_key"]] = _model_spec(g["model_key"], quantization=g["quantization"])
        if v["enabled"]:
            cfg.roles["verifier"] = v["model_key"]
            cfg.models[v["model_key"]] = _model_spec(v["model_key"], quantization="none", verifier=True)
        cfg.memory_policy = MemoryPolicy.from_env(dict(os.environ))
        tb, report = build_toolbox(cfg)
        result["toolbox_preflight"] = report.to_dict()
        blockers = [r for r in report.roles if r.role == "generator" or (v["enabled"] and r.role == "verifier") if not r.ready]
        if tb is None or blockers:
            raise CloudJobError("model preflight rejected the selected model stack; inspect toolbox_preflight")
        if v["enabled"] and tb.independent_verifier() is None:
            raise CloudJobError("configured verifier is not independent; refusing to report independent verification")
        result["status"] = "completed"
        for image_record, image_bytes in records:
            row = {"image_id": image_record["image_id"], "image_sha256": image_record["sha256"],
                   "status": "not_run", "real_inference": False,
                   "model_provenance": dict(provenance_base), "timings": {}, "memory": None,
                   "error": None, "result": None}
            t0 = time.perf_counter()
            try:
                from PIL import Image
                from io import BytesIO
                from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline
                image = Image.open(BytesIO(image_bytes)).convert("RGB")
                enh = manifest["enhancement_configuration"]
                prompt = manifest["prompt_configuration"]
                ucfg = UnderstandingConfig(
                    mode=prompt["effort"], category_hint=prompt["category_hint"],
                    enable_enhancement=enh["enabled"], enable_tavci=enh["tavci_enabled"],
                    tavci_transformations=tuple(enh["transformations"]),
                    tavci_targeted_claim_limit=enh["targeted_claim_limit"],
                    tavci_extra_call_budget=enh["extra_call_budget"],
                    tavci_use_grounder=enh["use_grounder"], tavci_use_ocr=enh["use_ocr"])
                pipeline_result = UnderstandingPipeline(tb, ucfg).run(image)
                load_info = dict(getattr(tb.generator, "load_info", {}) or {})
                resolved = load_info.get("revision_resolved") or load_info.get("revision")
                row["model_provenance"].update({"resolved_revision": resolved, "load_info": load_info,
                                                "verifier_load_info": dict(getattr(tb.verifier, "load_info", {}) or {}) if tb.verifier else None})
                caption = pipeline_result.candidates.get("original").caption if pipeline_result.candidates.get("original") else ""
                true_inference = bool(not pipeline_result.simulated and caption and resolved == g["revision"])
                row["status"] = "completed" if true_inference else "failed"
                row["real_inference"] = true_inference
                if not true_inference:
                    row["error"] = "pipeline returned no caption, simulated output, or resolved revision did not match the pinned revision"
                    result["status"] = "partial"
                row["result"] = pipeline_result.to_dict()
                row["timings"] = {"total_seconds": round(time.perf_counter() - t0, 3),
                                   "pipeline_timings_ms": pipeline_result.timings_ms,
                                   "model_load_seconds": load_info.get("load_seconds")}
                row["memory"] = tb.residency.report() if tb.residency else None
                if v["enabled"]:
                    row["model_provenance"]["independent_verification_configured"] = tb.independent_verifier() is not None
                    row["model_provenance"]["independent_verification_level"] = pipeline_result.verification.get("level")
            except Exception as exc:  # each failure is retained as a data record
                row["status"] = "failed"
                row["error"] = f"{type(exc).__name__}: {str(exc)[:500]}"
                row["timings"] = {"total_seconds": round(time.perf_counter() - t0, 3)}
                row["memory"] = tb.residency.report() if tb.residency else None
                result["status"] = "partial"
            result["image_results"].append(row)
        if result["status"] == "completed" and any(x["status"] != "completed" for x in result["image_results"]):
            result["status"] = "partial"
    except Exception as exc:
        result["status"] = "preflight_failed"
        result["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
        result["image_results"] = [{"image_id": r["image_id"], "image_sha256": r["sha256"],
                                     "status": "not_run", "real_inference": False,
                                     "model_provenance": dict(provenance_base), "timings": {}, "memory": None,
                                     "error": result["error"], "result": None} for r, _ in records]
    finally:
        if tb is not None:
            try:
                tb.release_all("Kaggle batch job finished")
            except Exception:
                pass
    result["finished_at_utc"] = utc_now()
    result["runtime"]["job_wall_seconds"] = round(time.perf_counter() - started, 3)
    archive = make_result_archive(manifest, result)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    output_zip.write_bytes(archive)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path, help="Consent-gated job ZIP, usually mounted from a private Kaggle Dataset")
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/TAVCI_result.zip"))
    parser.add_argument("--confirm-free-gpu", action="store_true", help="Use only after confirming Kaggle shows free GPU quota and a free accelerator is selected")
    args = parser.parse_args(argv)
    if args.confirm_free_gpu:
        os.environ["TAVCI_KAGGLE_FREE_GPU_CONFIRMED"] = "1"
    try:
        result = run_job(args.job, args.output, free_gpu_quota_confirmed=args.confirm_free_gpu)
    except CloudJobError as exc:
        parser.error(str(exc))
    print(json.dumps({"job_id": result["job_id"], "status": result["status"],
                      "result_archive": str(args.output), "images": len(result["image_results"]),
                      "real_inference_count": sum(r["real_inference"] for r in result["image_results"])}, indent=2))
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
