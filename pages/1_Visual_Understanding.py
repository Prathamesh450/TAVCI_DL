"""Visual Understanding: claim-verified descriptions, evidence ledger, inspection and enhancement-aware candidates.

Models are local only. The demo backend uses scripted test doubles: output is SIMULATED.
"""
from __future__ import annotations

import hashlib
import datetime as dt
import importlib.util
import io
import json
import logging
import math
import os
import re
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.image_enhancement import ImageLoadError, load_image  # noqa: E402
from src.model_registry import (CATALOG, MODES, RegistryConfig, build_toolbox, config_from_env,
                                generation_model_keys, registry_model_status,
                                verification_registry_rows, unload_all)  # noqa: E402
from src.model_router import MODES as EFFORT_MODES  # noqa: E402
from src.output_formats import FORMATS  # noqa: E402
from src.ui_helpers import (claim_boxes, claims_csv, claims_dataframe, demo_toolbox, draw_boxes, evidence_dataframe,  # noqa: E402
                            models_dataframe, result_json, sample_image_bytes)
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline  # noqa: E402
from src.development_caption import (development_source_fingerprint,
                                     load_development_caption_policy)  # noqa: E402
from src.usage import UsageTracker  # noqa: E402
from src.llama_cpp_backend import (GGUF_PROFILES, shared_server, local_resource_snapshot, local_cpu_resource_snapshot,
                                   _listener_process_info,
                                   start_session_server, reconcile_session_server_profile,
                                   release_session_server_lease,
                                   qwen_readiness_artifact_signature,
                                   resolve_llama_server_executable,
                                   session_owns_server_lease)  # noqa: E402
from src.server_lifecycle import derive_server_lifecycle  # noqa: E402
from src.standard_cpu_policy import (STANDARD_CPU_REQUEST_LOCK,
    evaluate_standard_cpu_resources, evaluate_standard_cpu_model_resources,
    evaluate_standard_cpu_request_resources)  # noqa: E402
from src.llama_application_runtime_bridge_v1 import (is_approved_preview_image,
    load_preview_image_bytes, configured_application_port, load_identity_config, APP_PORT)  # noqa: E402

SUPPORTED_UPLOAD_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _safe_local_error_summary(value):
    """Remove local absolute paths from ordinary UI error summaries."""
    text = str(value or "").replace("\r", " ").replace("\n", " ")
    text = re.sub(r"(?i)\b[A-Z]:\\[^\s\"']+", "[local path]", text)
    text = re.sub(r"(?<!:)\\\\[^\s\"']+", "[local path]", text)
    return text[:240]


def _runtime_sidecar_summary(path_value):
    if not path_value:
        return {"schema_version": "missing", "placement_attestation": "not available"}
    try:
        import json
        path = Path(path_value)
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        placement = payload.get("placement_attestation") or {}
        return {"schema_version": payload.get("schema_version", "unknown"),
                "server_pid": payload.get("server_pid"), "alias": payload.get("alias"),
                "cuda_initialization": placement.get("cuda_initialization", "not recorded"),
                "model_layer_placement": placement.get("model_layer_placement", "not recorded"),
                "projector_placement": placement.get("projector_placement", "not recorded")}
    except Exception as exc:
        return {"schema_version": "unreadable", "placement_attestation": _safe_local_error_summary(type(exc).__name__)}


def _render_analysis_readiness(generation_status, strategy, verification_config_ready, generation_ready, image_state,
                               resources, blockers, *, demo=False, toolbox_ready=True,
                               selected_verifier=None, verifier_rows=None,
                               verification_details=None, toolbox_state=None, toolbox_details=None):
    """Show a single, actionable readiness summary next to the Analyse action."""
    generation_status = generation_status if isinstance(generation_status, dict) else {}
    process_identity = generation_status.get("server_process_identity") or {}
    if not isinstance(process_identity, dict):
        process_identity = {}
    projector_integrity = generation_status.get("projector_integrity") or {}
    if not isinstance(projector_integrity, dict):
        projector_integrity = {}
    backend_name = generation_status.get("backend_name", generation_status.get("supported_backend", "Unknown"))
    gguf = "llama.cpp" in str(backend_name).lower()
    cpu_mode = generation_status.get("execution_mode") == "cpu"
    snapshot = resources or {}
    ram = snapshot.get("host_ram_available_gib")
    vram = snapshot.get("gpu_vram_free_gib")
    requirements = generation_status.get("resource_requirements") or {}
    minimum_ram = None if cpu_mode else requirements.get("minimum_available_ram_gib",
                                   requirements.get("minimum_available_ram_gib_for_verification", 4.0))
    if minimum_ram is not None and (type(minimum_ram) not in (int, float) or not math.isfinite(float(minimum_ram)) or float(minimum_ram) <= 0):
        minimum_ram = 4.0
    elif minimum_ram is not None:
        minimum_ram = float(minimum_ram)
    ram_ready = (True if cpu_mode else
                 type(ram) in (int, float) and math.isfinite(float(ram)) and float(ram) >= minimum_ram)
    vram_ready = (True if cpu_mode else
                  type(vram) in (int, float) and math.isfinite(float(vram)) and float(vram) >= 2.0)
    verifier_rows = verifier_rows or []
    if demo:
        hardware = "Demo only; no real model execution"
        server = "Not applicable (scripted test doubles)"
        projector = "Not applicable"
        cuda_runtime = "Not applicable (scripted test doubles)"
    else:
        hardware = ((f"CPU execution; available RAM {ram if ram is not None else 'unknown'} GiB is diagnostic; GPU/VRAM not required")
                    if cpu_mode else
                    (f"{'Ready' if ram_ready else 'Blocked'} / RAM {ram if ram is not None else 'unknown'} / {minimum_ram:.1f} GiB minimum; "
                     f"VRAM {vram if vram is not None else 'unknown'} / 2.0 GiB minimum; "
                     f"CUDA {'available' if snapshot.get('gpu_available') is True else 'unavailable/unknown'}"))
        server = (generation_status.get("endpoint_health_status", "Unknown") if gguf else "Not required for selected backend")
        projector = (generation_status.get("projector_integrity_status", "Unknown") if gguf else "Not used by selected backend.")
        cuda_runtime = ("Not required by Standard CPU policy" if cpu_mode else
                        generation_status.get("server_runtime_status", "Unknown") if gguf else
                        "Not required for selected backend")
    if strategy == "self":
        verification_model_name = generation_status.get("display_name", generation_status.get("registry_key", "Generation model"))
        verification_model_id = generation_status.get("model_id", "unknown")
        verification_model_status = ("Demo only" if demo else
                                     "Ready" if generation_status.get("runnable_for_generation") and generation_status.get("supported_for_verification", True) else "Blocked")
        verification_model_details = (f"{verification_model_name} ({verification_model_id}); same model instance as generation. "
                                      "Self-assessments are not independent verification.")
        if not generation_status.get("runnable_for_generation") and not demo:
            verification_model_details += " " + str(generation_status.get("readiness_reason") or
                                                       "The selected model's structured image-claim verification path is unavailable.")
    elif selected_verifier:
        verifier_row = next((row for row in verifier_rows if row.get("registry_key") == selected_verifier), None)
        verification_model_name = verifier_row.get("display_name", selected_verifier) if verifier_row else selected_verifier
        verification_model_id = verifier_row.get("model_id", "unknown") if verifier_row else "unknown"
        verification_model_status = ("Ready" if verifier_row and verifier_row.get("selectable_for_verification") else
                                      verifier_row.get("readiness_status", "Unknown") if verifier_row else "Unknown")
        verification_model_details = (f"{verification_model_name} ({verification_model_id}); separate verifier. "
                                      "No automatic self-verification fallback.")
        if verifier_row and standard_cpu_mode and verifier_row.get("selectable_for_verification"):
            verification_model_details += " Installed and adapter-compatible; it will load after the generator is released."
        if verifier_row and not verifier_row.get("selectable_for_verification"):
            verification_model_details += " " + str(verifier_row.get("readiness_reason") or verifier_row.get("reason") or
                                                       "Verifier readiness is not established.")
    else:
        verification_model_status = "Not selected"
        verification_model_details = ("Cross-model verification requires an explicit registry-selected verifier. "
                                      "No model is selected and none will be substituted automatically.")
    standard_cpu_qwen = bool(cpu_mode and generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu")
    cpu_admission = (generation_status.get("resource_requirements") or {}).get("admission") or {}
    cpu_pressure = cpu_admission.get("system_commit_used_percent")
    cpu_blockers = [str(item).lower() for item in cpu_admission.get("blockers", [])]
    cpu_telemetry_unavailable = any(
        phrase in blocker for blocker in cpu_blockers for phrase in (
            "telemetry is missing", "telemetry is invalid", "timestamp is missing",
            "timestamp is invalid", "telemetry is stale", "telemetry is unavailable",
            "available host ram measurement is missing or invalid"))
    cpu_ram_low = any("below the standard cpu prelaunch floor" in blocker for blocker in cpu_blockers)
    cpu_ram_status = ("Memory telemetry unavailable" if cpu_telemetry_unavailable else
                      "Insufficient RAM" if cpu_ram_low else
                      "Ready" if cpu_admission.get("ready") else "Blocked")
    rows = [
        {"Check": "Execution backend", "Status": "CPU" if cpu_mode else generation_status.get("backend_name", "Unknown"),
         "Details": "Standard is a local non-research CPU workflow; no CUDA or GPU fallback is used." if cpu_mode else
                    "Selected backend is determined by the active model configuration."},
        {"Check": "Generation model", "Status": generation_status.get("readiness_status", "Unknown"),
         "Details": generation_status.get("readiness_reason") or generation_status.get("reason") or "Readiness reason unavailable."},
        {"Check": "Inference server", "Status": server,
         "Details": (f"PID {generation_status.get('server_pid') or 'unknown'}; "
                     f"{process_identity.get('executable_path') or 'executable identity unknown'}; "
                     "health and expected alias are assessed separately from CUDA placement.") if gguf else
                    "Selected backend does not use a separate llama.cpp server."},
        {"Check": "Multimodal projector", "Status": projector,
         "Details": ((projector_integrity.get("reason", "") +
                      " GPU placement is assessed separately by CUDA runtime attestation.") if gguf else
                     "Not used by selected backend.")},
        {"Check": "CUDA runtime attestation", "Status": cuda_runtime,
         "Details": generation_status.get("server_runtime_reason", "") if gguf else
                    "No separate llama.cpp CUDA attestation is required for the selected backend."},
         {"Check": "RAM and VRAM", "Status": ("Ready" if demo else
              cpu_ram_status if standard_cpu_qwen else
             "Ready" if cpu_mode or (ram_ready and vram_ready and snapshot.get("gpu_available") is True) else "Blocked"),
         "Details": ((f"Available RAM {ram if ram is not None else 'unknown'} GiB; CPU execution; "
             f"{'sequential execution recommended' if strategy == 'cross_model' else 'RAM is diagnostic'} except fresh critical OS pressure; GPU/VRAM not required; "
             f"Windows commit pressure {f'{cpu_pressure:.1f}% used' if isinstance(cpu_pressure, (int, float)) else 'unavailable'}; "
              f"{(cpu_admission.get('current_snapshot') or {}).get('windows_memory_telemetry_error') or (generation_status.get('resource_requirements') or {}).get('current_snapshot', {}).get('windows_memory_telemetry_error') or ''} "
             "provisional model working-set estimate and 3.0 GiB Windows reserve are informational only.")
             if standard_cpu_qwen else hardware + ("; 3.0 GiB Windows reserve is informational only" if cpu_mode else "; 3.0 GiB Windows reserve is unchanged and is not subtracted twice"))},
        {"Check": "Verification strategy", "Status": "Ready" if verification_config_ready else "Blocked",
         "Details": verification_details or (strategy.replace("_", " ") + ("; generation and verification use the same model" if strategy == "self" else "; separate verifier must be selected and ready"))},
        {"Check": "Verification model", "Status": verification_model_status,
         "Details": verification_model_details},
        {"Check": "Toolbox", "Status": "Ready" if toolbox_ready else (toolbox_state or "Blocked"),
         "Details": "Configured execution path constructed." if toolbox_ready else
                    (toolbox_details or "Toolbox readiness is not established.")},
        {"Check": "Analysis", "Status": "Ready" if (generation_ready and verification_config_ready and toolbox_ready and image_state == "Ready") else "Blocked",
         "Details": ("All current image, generation, verification and toolbox gates passed." if
                     generation_ready and verification_config_ready and toolbox_ready and image_state == "Ready" else
                     "Analysis requires a valid image, a runnable generation model, a valid verification configuration and a constructed toolbox. See the blockers below.")},
        {"Check": "Uploaded image", "Status": image_state,
         "Details": "Accepted formats: JPG, JPEG, PNG, BMP, WEBP; upload limit 50 MiB, decoded limit 40 MP."},
        {"Check": "llama.cpp fit profile", "Status": "Unavailable (informational only)",
         "Details": "No measured profile is recorded; this is not a readiness gate."},
    ]
    st.subheader("Analysis readiness")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    unique_blockers = list(dict.fromkeys(_safe_local_error_summary(item).strip()
                                        for item in blockers if str(item).strip()))
    if unique_blockers:
        st.error("Analysis unavailable:\n" + "\n".join(f"- {item}" for item in unique_blockers))
    if (not demo and not cpu_mode and gguf and not generation_status.get("runnable_for_generation")
            and generation_status.get("server_runtime_status") == "Attestation missing or invalid"):
        st.info(
            "CUDA-required Qwen analysis needs genuine schema-3 runtime evidence for CUDA initialization, "
            "actual model-layer placement, and multimodal-projector execution. A legacy sidecar cannot be "
            "upgraded by editing JSON. Use the Local GGUF server panel's ownership-safe replacement workflow; "
            "stop an external server only through its original launcher."
        )
    if not unique_blockers and image_state == "Ready" and verification_config_ready and generation_ready and toolbox_ready:
        st.success("Analysis is ready for the selected configuration.")


@st.cache_data(ttl=5, max_entries=8, show_spinner=False)
def _cached_readiness_snapshot(mode, generation_key, quantization, vram_reserve_gb,
                               cpu_offload, refresh_generation, server_running=None,
                               readiness_signature=None, resource_snapshot=None,
                               application_analysis_mode=None, application_port=None,
                               application_executable=None, standard_cpu_mode=False):
    """Cache readiness only while resource and live-server identity snapshots are unchanged."""
    cfg = config_from_env(env=dict(os.environ)) if standard_cpu_mode else config_from_env()
    cfg.mode = mode
    cfg.standard_cpu_mode = bool(standard_cpu_mode)
    if mode == "local":
        cfg.roles["local"] = generation_key
    cfg.default_quantization = None if quantization == "none" else quantization
    cfg.memory_policy.vram_reserve_gb = float(vram_reserve_gb)
    cfg.memory_policy.cpu_fallback = "allow" if cpu_offload else "never"
    selected_spec = cfg.spec(generation_key)
    from src.model_registry import ModelSpec
    standard_cpu_options = ({"device": "cpu", "quantization": None, "cpu_offload": False,
                             "local_files_only": True} if standard_cpu_mode and selected_spec.kind in {"hf_local", "blip"} else {})
    cfg.models[generation_key] = ModelSpec(**{**selected_spec.__dict__,
        "options": {**selected_spec.options, **standard_cpu_options, "cpu_offload": (False if standard_cpu_mode else bool(cpu_offload)),
                    "cpu_ram_reserve_gb": cfg.memory_policy.ram_reserve_gb,
                    "vram_reserve_gb": cfg.memory_policy.vram_reserve_gb,
                    "local_files_only": True,
                    **({"application_analysis_mode": application_analysis_mode,
                        "port": int(application_port),
                        "llama_server_executable": str(application_executable)}
                       if application_analysis_mode else {}),
                    **({"attach_existing_server": False if selected_spec.options.get("profile_key") == "qwen2.5-vl-3b-cpu" else True}
                       if selected_spec.kind == "llama_cpp" else {})}})
    try:
        generation_status = registry_model_status(generation_key, cfg=cfg,
                                                  resource_snapshot=resource_snapshot)
    except Exception as exc:  # show a concise diagnostic rather than hiding it or breaking the page
        generation_status = {"registry_key": generation_key, "installed": False, "compatible": False,
                             "runnable_for_generation": False, "readiness_status": "Compatibility error",
                             "readiness_reason": f"Readiness check failed: {type(exc).__name__}: {str(exc)[:180]}",
                             "installation_status": "unknown", "local_installation_status": "Unresolved",
                             "runtime_package_availability": {}, "resource_requirements": {}}
    try:
        rows = verification_registry_rows(cfg=cfg, generator_key=generation_key)
    except Exception as exc:
        # One registry exception should produce an explicit unknown row, not an
        # empty table that looks like a supported model list.
        rows = [{"registry_key": key, "display_name": CATALOG[key].display_name or key,
                 "model_id": CATALOG[key].model_id, "family": CATALOG[key].family,
                 "architecture": CATALOG[key].architecture,
                 "supported_for_verification": CATALOG[key].verification_supported,
                 "supports_image_input": CATALOG[key].supports_image_input,
                 "verification_adapter_status": "Unknown", "local_installation_status": "Unknown",
                 "hardware_readiness": "Unknown", "readiness_status": "Unknown",
                 "availability": "Unavailable", "selectable_for_verification": False,
                 "reason": f"Registry readiness check failed: {type(exc).__name__}: {str(exc)[:180]}"}
                for key, spec in CATALOG.items()
                if spec.supports_image_input]

    optional_providers = {}
    for key in ("clip-b32", "owlv2"):
        spec = CATALOG[key]
        try:
            from src.model_registry import _cached_hf_snapshot
            installed, install_state, detail = _cached_hf_snapshot(spec, spec.options.get("cache_dir"))
            optional_providers[key] = {"display_name": spec.display_name or key, "model_id": spec.model_id,
                                       "installed": installed, "installation_status": install_state,
                                       "local_path": detail if installed else None,
                                       "reason": "" if installed else detail,
                                       "required_packages": {"torch": importlib.util.find_spec("torch") is not None,
                                                             "transformers": importlib.util.find_spec("transformers") is not None,
                                                             "huggingface_hub": importlib.util.find_spec("huggingface_hub") is not None}}
        except Exception as exc:
            optional_providers[key] = {"display_name": spec.display_name or key, "model_id": spec.model_id,
                                       "installed": False, "installation_status": "unresolved",
                                       "reason": f"Local status check failed: {type(exc).__name__}: {str(exc)[:160]}",
                                       "required_packages": {}}
    return generation_status, rows, optional_providers

st.set_page_config(page_title="Visual Understanding", page_icon="🔍", layout="wide")
st.title("Visual Understanding")
st.caption("The selected model-generated caption is shown as a draft beside its separate claim-level evidence assessment. "
           "Support values are uncalibrated evidence strengths, not probabilities.")


# ----------------------------------------------------------------------------- sidebar
def sidebar():
    sb = st.sidebar
    sb.header("Models")
    analysis_mode = sb.radio(
        "Analysis mode", ["standard", "engineering_preview", "official_research"], index=0,
        format_func=lambda value: {"standard": "Standard Visual Understanding",
                                  "engineering_preview": "Engineering Preview",
                                  "official_research": "Official Research Analyse"}[value],
        key="vu_analysis_mode",
        help="Engineering Preview is non-research and fixed-image only. Official Research Analyse requires an explicit approval for the exact runtime fingerprint.")
    app_runtime_mode = analysis_mode if analysis_mode != "standard" else None
    preview_consent = False
    if analysis_mode == "engineering_preview":
        if st.session_state.pop("vu_preview_authorization_consumed", False):
            st.session_state["vu_preview_consent"] = False
        sb.warning("ENGINEERING PREVIEW · non-research · fixed geometric image only · no A–G, annotations, or persistent research results.")
        preview_consent = sb.checkbox("I explicitly authorize one real, non-research inference on the pinned geometric image in this session.", value=False, key="vu_preview_consent")
        sb.caption("This checkbox is an explicit user action; selecting preview mode alone does not authorize inference.")
    elif analysis_mode == "official_research":
        sb.info("Official Research Analyse remains gated by an accepted live runtime receipt and explicit approval of the exact candidate fingerprint.")
    backend = sb.radio("Backend", ["Configured models", "Demo (scripted test doubles)"], index=0,
                       help="Demo output is SIMULATED and meaningless; it only lets you explore the interface.")
    standard_cpu_mode = analysis_mode == "standard" and backend.startswith("Configured")
    if standard_cpu_mode:
        sb.info("Execution mode: CPU · local non-research. Standard does not require CUDA, GPU VRAM, or research runtime approval.")
    reg_mode = sb.selectbox("Model stack", ["baseline", "local"],
                            index=1 if os.environ.get("EAIC_MODE", "local") == "local" else 0,
                            help="baseline = BLIP caption only; local = open-weight models on this machine")
    cfg = config_from_env(env=dict(os.environ)) if standard_cpu_mode else config_from_env()
    cfg.mode = reg_mode
    cfg.standard_cpu_mode = standard_cpu_mode
    local_choices = generation_model_keys("local")
    if standard_cpu_mode:
        local_choices = [key for key in local_choices
                         if CATALOG[key].kind != "llama_cpp"
                         or CATALOG[key].options.get("profile_key") == "qwen2.5-vl-3b-cpu"]
    if app_runtime_mode:
        reg_mode = "local"
        local_choices = ["gguf-qwen2.5-vl-3b"]
    current_local = cfg.roles.get("local", "qwen2.5-vl-3b")
    local_model = sb.selectbox("Local vision-language model", local_choices,
                               index=local_choices.index(current_local) if current_local in local_choices else 0,
                               format_func=lambda key: ("Qwen2.5-VL-3B GGUF Q4_K_M - CPU" if key == "gguf-qwen2.5-vl-3b-cpu"
                                                        else CATALOG[key].display_name or key),
                               help="A hardware preflight checks the chosen model before analysis starts.",
                               disabled=bool(app_runtime_mode))
    selected_gguf_profile = local_model if reg_mode == "local" and backend.startswith("Configured") and local_model.startswith("gguf-") else None
    # Reconcile only the lease owned by this Streamlit session. The lifecycle
    # helper never adopts or terminates an unrelated listener.
    reconcile_session_server_profile(st.session_state, selected_gguf_profile)
    if st.session_state.get("vu_gguf_lifecycle_profile") != selected_gguf_profile:
        st.session_state.pop("vu_gguf_server_action", None)
        st.session_state.pop("vu_gguf_last_start_error", None)
        st.session_state["vu_gguf_lifecycle_profile"] = selected_gguf_profile
    status = {}
    server = None
    live_resources = local_cpu_resource_snapshot() if standard_cpu_mode else local_resource_snapshot()
    live_listener = {}
    application_config_error = None
    application_port = 8091
    application_executable = None
    if app_runtime_mode:
        default_candidate = Path(os.environ.get(
            "EAIC_TAVCI_APP_LLAMA_SERVER",
            os.environ.get("EAIC_LLAMA_SERVER", "llama-server.exe"),
        )).expanduser()
        try:
            load_identity_config()
            application_port = configured_application_port()
            application_executable = resolve_llama_server_executable(
                os.environ.get("EAIC_TAVCI_APP_LLAMA_SERVER", str(default_candidate)))
        except (OSError, ValueError) as exc:
            application_config_error = f"Pinned application runtime configuration is invalid: {type(exc).__name__}: {exc}"
            application_port = APP_PORT
            application_executable = resolve_llama_server_executable(str(default_candidate))
    if local_model.startswith("gguf-"):
        profile=GGUF_PROFILES[local_model[5:]]
        if profile.execution_mode == "cpu":
            from src.standard_cpu_policy import load_cpu_gguf_profile, resolve_cpu_gguf_server_executable
            cpu_profile = load_cpu_gguf_profile()
            root = Path(os.environ.get("EAIC_GGUF_DIR", str(Path(__file__).resolve().parents[1] / "models" / "gguf"))).resolve()
            exe = resolve_cpu_gguf_server_executable(cpu_profile)
            application_port = profile.server_port
            server = shared_server(exe,root/profile.model_file,root/profile.mmproj_file,alias=profile.alias,
                port=profile.server_port,context_size=profile.context_size,gpu_layers=0,
                mmproj_offload=False,parallel=1,execution_mode="cpu",device="none",mmproj_device="none",
                kv_offload=False,threads=int(cpu_profile["server"]["threads"]),
                batch_size=int(cpu_profile["server"]["batch_size"]),ubatch_size=int(cpu_profile["server"]["ubatch_size"]))
        else:
            root=Path(os.environ.get("EAIC_GGUF_DIR","models/gguf")); exe=(application_executable or resolve_llama_server_executable(os.environ.get("EAIC_LLAMA_SERVER","llama-server.exe")))
            server=shared_server(exe,root/profile.model_file,root/profile.mmproj_file,alias=profile.alias,
                port=application_port,context_size=profile.context_size,gpu_layers=profile.gpu_layers,
                mmproj_offload=profile.mmproj_offload,parallel=profile.parallel)
        status=server.status()
        live_listener = _listener_process_info(application_port)
        listener_running = bool(live_listener.get("listening"))
        process_running = bool(status.get("running"))
        current_server_running = listener_running or process_running
        sb.caption(f"Backend: llama.cpp GGUF · {profile.key} · Q4_K_M + {profile.projector_quantization} projector · context {profile.context_size} · GPU layers requested {profile.gpu_layers} · mmproj GPU offload {profile.mmproj_offload} · parallel {profile.parallel}")
        sb.caption(f"Observed loopback listener on 127.0.0.1:{application_port}: {'present' if listener_running else 'not present'}; PID {live_listener.get('pid') or status.get('pid') or 'unknown'}.")
        sb.json({"measured_current_resources":live_resources,"server_pid":live_listener.get("pid") or status.get("pid"),
                 "server_process_rss_gib":status.get("process_rss_gib"),
                 "server_process_gpu_memory_mib":status.get("process_gpu_memory_mib"),
                 "configured_executable":str(exe),
                 "model_bytes":status['model_bytes'],"projector_bytes":status['mmproj_bytes'],
                 "gpu_layers_requested":server.gpu_layers,"mmproj_offload_requested":server.mmproj_offload,
                 "parallel":server.parallel,"context_size":server.context_size,
                 "fit_estimate":"unavailable; no llama.cpp profile has been measured"})
        sb.caption("No measured llama.cpp fit profile is recorded. This estimate is informational and is not a readiness gate.")
        sb.warning("Current resource readings are snapshots, not peak values or proof that the model fits.")
    q_choices = ["4bit", "8bit", "none"]
    q_labels = {"4bit": "4-bit NF4 with double quantization", "8bit": "8-bit bitsandbytes", "none": "Full precision"}
    default_q = cfg.default_quantization if cfg.default_quantization in q_choices else "4bit"
    quantization = sb.selectbox("Local weight format", q_choices,
                                index=q_choices.index("none") if standard_cpu_mode else q_choices.index(default_q),
                                format_func=lambda x: q_labels[x],
                                disabled=standard_cpu_mode,
                                help=("CPU Standard uses the model's installed unquantized local checkpoint; bitsandbytes quantization requires CUDA." if standard_cpu_mode else
                                      "The selected configuration is checked before inference. Unsupported combinations are refused."))
    reserve_gb = sb.number_input("GPU memory reserve (GB)", 0.5, 4.0, float(cfg.memory_policy.vram_reserve_gb), 0.25,
                                 help="Reserved for Windows display, CUDA context, and memory fragmentation.")
    cpu_offload = sb.checkbox("Allow bounded CPU offload", False, disabled=bool(app_runtime_mode),
                              help="Uses Accelerate max_memory limits and preserves the system RAM reserve. Qwen application modes require the pinned CUDA-only path.")
    sb.header("Verification Configuration")
    verification_strategy = sb.radio(
        "Verification strategy", ["self", "cross_model"], index=0, horizontal=True,
        format_func=lambda value: "Self-verification" if value == "self" else "Cross-model verification",
        key="vu_verification_strategy",
        help="Verification runs after target selection and never contributes selector scores or human labels.")
    if verification_strategy == "self":
        sb.caption("The caption-generation model also verifies selected atomic claims against the original image. Results are self-assessments, not independent verification.")
        if standard_cpu_mode:
            dev_policy = load_development_caption_policy()
            sb.caption(f"Phase 26.1 caption improvement uses one bounded text-only structured extraction request and one batched original-image self-assessment request when four-view analysis is enabled. Total per-image calls remain capped at {dev_policy['reconstruction']['max_model_calls_per_image']}. Self-assessment is model-assisted, not independent evidence or human ground truth.")
    else:
        sb.caption("A separate registry-selected vision-language model checks selected atomic claims against the original image. Its prediction is not human ground truth.")

    refresh_key = "vu_model_status_refresh_generation"
    st.session_state.setdefault(refresh_key, 0)
    if sb.button("Refresh model status", help="Rechecks local cache files, dependencies and current RAM/VRAM. It does not download weights or launch inference."):
        st.session_state[refresh_key] += 1
    sb.caption("Readiness refreshes when resource readings, loopback server identity, configuration, or the refresh control changes. Checks do not load weights or run inference.")

    generation_key = local_model if reg_mode == "local" else "blip-base"
    if not selected_gguf_profile:
        live_listener = {}
    readiness_signature = (live_resources.get("host_ram_available_gib"),
                           live_resources.get("gpu_vram_free_gib"),
                           bool(live_resources.get("gpu_available")),
                           live_listener.get("pid"), live_listener.get("process_create_time_epoch"),
                           live_listener.get("executable_path"))
    # Standard CPU readiness depends on authentic Windows commit, physical
    # pressure, and capture freshness in addition to available RAM. Preserve
    # the complete source snapshot so cache identity and admission see the same
    # measured values. Other backends retain their existing compact signature.
    cached_resource_snapshot = (dict(live_resources) if standard_cpu_mode else {
        key: live_resources.get(key) for key in
        ("host_ram_available_gib", "gpu_available", "gpu_vram_free_gib", "gpu_vram_total_gib")})
    if selected_gguf_profile:
        profile = GGUF_PROFILES[selected_gguf_profile[5:]]
        asset_paths = (root / profile.model_file, root / profile.mmproj_file, exe, root / "manifest.json")
        sidecar_dir = Path(__file__).resolve().parents[1] / "results" / "llama_logs"
        asset_signature, sidecar_signature, log_signature = qwen_readiness_artifact_signature(
            asset_paths, sidecar_dir, os.environ.get("EAIC_LLAMA_SERVER_ATTESTATION"))
        readiness_signature = (*readiness_signature, asset_signature, sidecar_signature, log_signature,
                               os.environ.get("EAIC_LLAMA_SERVER_ATTESTATION", ""))
    generation_status, verifier_rows, optional_provider_status = _cached_readiness_snapshot(
        reg_mode, generation_key, quantization, float(reserve_gb), bool(cpu_offload),
        int(st.session_state[refresh_key]),
        (bool(status.get("running") or live_listener.get("listening")) if selected_gguf_profile else None),
        readiness_signature, cached_resource_snapshot, app_runtime_mode, application_port,
        str(application_executable) if application_executable else None,
        standard_cpu_mode)
    if standard_cpu_mode:
        generation_status = {**generation_status, "execution_mode": "cpu",
                             "execution_backend_label": ("CPU (local llama.cpp GGUF)" if cfg.spec(generation_key).kind == "llama_cpp"
                                                          else "CPU (local Transformers)")}
    runnable_verifiers = [row["registry_key"] for row in verifier_rows
                          if row.get("selectable_for_verification")]
    selected_verifier_id = st.session_state.get("vu_verification_selected_model_id")
    verifier_model = None
    selected_row = None
    if verification_strategy == "cross_model":
        sb.subheader("Cross-model verifier selection")
        sb.caption("All registered image-capable candidates remain visible. A blocked candidate may be inspected, but Analyse stays disabled until the explicit selection passes installation, checkpoint, adapter, and live resource checks. No model is substituted.")
        candidate_rows = [row for row in verifier_rows
                          if row.get("registry_key") and row.get("supports_image_input")]
        candidate_ids = [str(row["registry_key"]) for row in candidate_rows]
        candidate_lookup = {str(row["registry_key"]): row for row in candidate_rows}
        if candidate_rows:
            sb.dataframe(pd.DataFrame([{
                "Model": row.get("display_name", row.get("registry_key")),
                "Model ID": row.get("model_id"),
                "Family": row.get("family"),
                "Architecture": row.get("architecture"),
                "Size": row.get("parameter_size") or "Unknown",
                "Quantization": row.get("quantization") or "Not applicable / unknown",
                "Backend": row.get("supported_backend", row.get("backend")),
                "Installed": row.get("local_installation_status", row.get("installation_status")),
                "Compatibility": row.get("compatibility_status", "Unknown"),
                "Image input": bool(row.get("supports_image_input")),
                "Adapter": row.get("verification_adapter_status", "Unknown"),
                "Resources": row.get("hardware_readiness", "Unknown"),
                "Selectable now": bool(row.get("selectable_for_verification")),
                "Reason": row.get("readiness_reason") or row.get("reason") or "No blocker reported.",
            } for row in candidate_rows]), hide_index=True, width="stretch")
        else:
            sb.info("The registry currently has no image-capable verifier candidates.")
        placeholder = ""
        options = [placeholder, *candidate_ids]
        widget_value = st.session_state.get("vu_verifier_picker")
        starting_id = widget_value if widget_value in options else (
            selected_verifier_id if selected_verifier_id in options else placeholder)
        # Streamlit's selectbox cannot disable individual choices consistently
        # across supported versions, so blocked models stay inspectable here.
        if widget_value is not None and widget_value not in options:
            # Drop only a stale widget value; the durable selected-model ID is
            # retained below and is never silently replaced.
            st.session_state.pop("vu_verifier_picker", None)
        selected_value = sb.selectbox(
            "Verification model", options, index=options.index(starting_id),
            format_func=lambda key: ("Select a verifier explicitly" if not key else
                f"{candidate_lookup[key].get('display_name', key)} · {candidate_lookup[key].get('family', 'unknown family')}"),
            key="vu_verifier_picker",
            help="All registered image-capable models are listed. Ineligible selections are retained for inspection but cannot run.")
        verifier_model = selected_value or None
        if verifier_model:
            st.session_state["vu_verification_selected_model_id"] = verifier_model
            selected_verifier_id = verifier_model
            selected_row = candidate_lookup.get(verifier_model)
        elif not selected_verifier_id or selected_verifier_id in candidate_ids:
            st.session_state.pop("vu_verification_selected_model_id", None)
            selected_verifier_id = None
        else:
            sb.warning(f"Previously selected verifier '{selected_verifier_id}' is no longer in the registry. It was not replaced; choose an explicitly listed model.")
        if not runnable_verifiers:
            sb.info("No candidate currently passes all readiness checks. The table shows the blocker for each registered model.")
        if selected_row and not selected_row.get("selectable_for_verification"):
            sb.warning(f"Selected verifier is currently blocked: {selected_row.get('readiness_reason') or selected_row.get('reason') or 'readiness is not established'}")
        selected_row = next((row for row in verifier_rows if row.get("registry_key") == verifier_model), None)
        if selected_row:
            sb.caption(f"Explicitly selected verifier registry ID: {selected_row.get('registry_key')} · checkpoint: {selected_row.get('model_id')}.")
        if selected_row and selected_row.get("family_warning"):
            sb.warning(selected_row["family_warning"])
    else:
        verifier_model = None
        generation_spec = cfg.spec(generation_key)
        sb.write(f"Verification model: **{generation_spec.display_name or generation_spec.key}** ({generation_spec.model_id}) — same instance as generation.")

    # Keep the choice in RegistryConfig for the normal backend path; do not infer
    # or replace a missing verifier with another model.
    cfg.mode = reg_mode
    cfg.standard_cpu_mode = standard_cpu_mode
    cfg.roles["local"] = local_model
    cfg.default_quantization = None if standard_cpu_mode or quantization == "none" else quantization
    cfg.memory_policy.vram_reserve_gb = float(reserve_gb)
    cfg.memory_policy.cpu_fallback = "allow" if cpu_offload else "never"
    cfg.verification_strategy = verification_strategy
    cfg.verifier_model_id = verifier_model
    cfg.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
    # Standard CPU cross-model mode performs generation and selection first,
    # then explicitly unloads/releases the generator before loading its verifier.
    # Other execution policies keep their own independent gates.
    cfg.sequential_model_loading = True
    if verifier_model is None:
        cfg.roles.pop("verifier", None)
    else:
        cfg.roles["verifier"] = verifier_model
    local_spec = cfg.spec(local_model)
    from src.model_registry import ModelSpec
    cfg.models[local_model] = ModelSpec(**{**local_spec.__dict__,
                                           "options": {**local_spec.options,
                                                       **({"device": "cpu", "quantization": None, "cpu_offload": False}
                                                          if standard_cpu_mode and local_spec.kind in {"hf_local", "blip"} else {}),
                                                       "cpu_offload": False if standard_cpu_mode else cpu_offload,
                                                       "cpu_ram_reserve_gb": cfg.memory_policy.ram_reserve_gb,
                                                       "vram_reserve_gb": cfg.memory_policy.vram_reserve_gb,
                                                       "local_files_only": True,
                                                       **({"application_analysis_mode": app_runtime_mode,
                                                           "port": application_port,
                                                           "llama_server_executable": str(application_executable)}
                                                          if app_runtime_mode else {}),
                                                       **({"attach_existing_server": False if local_spec.options.get("profile_key") == "qwen2.5-vl-3b-cpu" else True}
                                                          if local_spec.kind == "llama_cpp" else {})}})

    validation_reasons = []
    if application_config_error:
        validation_reasons.append(application_config_error)
    generation_ready = bool(generation_status.get("runnable_for_generation", False))
    if backend.startswith("Demo"):
        generation_ready = True
    elif not generation_ready:
        validation_reasons.append(
            f"generation model is not ready ({generation_status.get('readiness_status', 'Unknown')}): "
            f"{generation_status.get('readiness_reason') or generation_status.get('reason') or 'readiness could not be established'}")

    verification_config_ready = True
    verification_details = ""
    generation_spec = cfg.spec(generation_key)
    if verification_strategy == "self" and not generation_spec.verification_supported:
        verification_config_ready = False
        validation_reasons.append("the selected generation model has no registered structured image-claim verification path")
    if backend.startswith("Demo"):
        if verification_strategy == "cross_model":
            verification_config_ready = False
            validation_reasons.append("Demo mode uses scripted test doubles and cannot run a registry-selected cross-model verifier")
    if verification_strategy == "cross_model":
        if not verifier_model:
            verification_config_ready = False
            if selected_verifier_id:
                validation_reasons.append(f"previously selected verifier '{selected_verifier_id}' is not currently selectable; choose an available verifier explicitly")
            else:
                validation_reasons.append("no compatible verifier has been explicitly selected")
        elif not selected_row or not selected_row.get("selectable_for_verification"):
            verification_config_ready = False
            validation_reasons.append("the selected verifier does not pass current installation, adapter, image-input, dependency and resource checks")
        else:
            from src.verification import validate_model_pair
            try:
                validate_model_pair("cross_model", generation_spec, cfg.spec(verifier_model))
            except ValueError as exc:
                verification_config_ready = False
                validation_reasons.append(str(exc))
    verification_details = (f"{verification_strategy.replace('_', ' ')} configuration is valid; "
                            + ("the selected generator is also the verifier." if verification_strategy == "self" else
                               f"explicit verifier registry ID: {verifier_model}; no fallback is used."))
    if not verification_config_ready:
        verification_details = "Verification configuration is invalid: " + "; ".join(
            item for item in validation_reasons if "verif" in item.lower() or "demo mode" in item.lower())
    elif not generation_ready and not backend.startswith("Demo"):
        verification_details += " The generation model is blocked, so analysis cannot run yet."

    if verification_config_ready and backend.startswith("Demo"):
        sb.warning("Demo configuration is ready for interface exploration only; outputs remain SIMULATED.")
    elif verification_config_ready and generation_ready:
        sb.caption("Model preflight passed; final readiness is shown beside Analyse.")

    if server is not None and selected_gguf_profile and not standard_cpu_mode:
        from src.llama_cpp_backend import _SERVER_POOL
        profile = GGUF_PROFILES[selected_gguf_profile[5:]]
        owned_status = server.status()
        live_listener = _listener_process_info(server.port)
        start_reasons = []
        if not exe.is_file():
            start_reasons.append("configured llama-server executable is unavailable")
        if application_config_error:
            start_reasons.append(application_config_error)
        model_integrity = generation_status.get("model_integrity") or {}
        projector_integrity = generation_status.get("projector_integrity") or {}
        if not model_integrity.get("ready"):
            start_reasons.append("configured model file identity is not verified")
        if not projector_integrity.get("ready"):
            start_reasons.append("configured projector file identity is not verified")
        if live_listener.get("inspection_status", "available") != "available":
            start_reasons.append(f"port {server.port} ownership could not be inspected")
        ram_gib = live_resources.get("host_ram_available_gib")
        vram_gib = live_resources.get("gpu_vram_free_gib")
        if ram_gib is None or float(ram_gib) < 4.0:
            start_reasons.append("available host RAM is unknown or below the required 4 GiB")
        if live_resources.get("gpu_available") is not True:
            start_reasons.append("CUDA availability is false or unknown")
        if vram_gib is None or float(vram_gib) < 2.0:
            start_reasons.append("free VRAM is unknown or below the required 2 GiB")
        if any(other is not server and other.status().get("running") for other in _SERVER_POOL.values()):
            start_reasons.append("another TAVCI-managed server process is active")

        owns_session_lease = session_owns_server_lease(st.session_state, server, local_model)
        runtime_attested = bool(generation_status.get("server_runtime_ready"))
        action_state = st.session_state.get("vu_gguf_server_action")
        lifecycle = derive_server_lifecycle(
            process_running=bool(owned_status.get("running")),
            process_identity=owned_status.get("process_identity"),
            listener=live_listener,
            current_session_owns_server=owns_session_lease,
            runtime_attested=runtime_attested,
            start_preflight_reasons=start_reasons,
            action_state=action_state)

        sidecar_summary = _runtime_sidecar_summary(generation_status.get("attestation_path"))
        resource_ready = bool(ram_gib is not None and float(ram_gib) >= 4.0
                              and live_resources.get("gpu_available") is True
                              and vram_gib is not None and float(vram_gib) >= 2.0)
        sb.subheader("Local GGUF server")
        server_rows = [
            {"Check": "Lifecycle state", "Status": lifecycle.state.value,
             "Details": f"Process running: {lifecycle.process_running}; loopback listener: {lifecycle.listener_running}."},
            {"Check": "Ownership", "Status": lifecycle.ownership,
             "Details": "This Streamlit session owns a matching active lease." if owns_session_lease else lifecycle.stop_reason},
            {"Check": "Endpoint", "Status": "127.0.0.1 listener present" if lifecycle.listener_running else "No listener observed",
             "Details": f"Port {server.port}; alias {server.alias}; PID {live_listener.get('pid') or owned_status.get('pid') or 'unknown'}."},
            {"Check": "Launcher configuration", "Status": "Configured",
             "Details": f"{server.executable} · context {server.context_size} · GPU layers requested {server.gpu_layers} · projector offload {server.mmproj_offload} · parallel {server.parallel}."},
            {"Check": "Runtime evidence schema", "Status": ("application bridge v1" if app_runtime_mode else str(sidecar_summary.get("schema_version", "missing"))),
             "Details": ("Current app-owned bridge-v1 runtime evidence and live identity are required; a rejected historical receipt is never consumed." if app_runtime_mode else
                         "Schema 3 identity is required; schema version alone does not prove CUDA or projector placement.")},
            {"Check": "Runtime attestation", "Status": generation_status.get("server_runtime_status", "Unknown"),
             "Details": generation_status.get("server_runtime_reason", "Runtime evidence has not been established.")},
            {"Check": "Resource readiness", "Status": "Ready" if resource_ready else "Blocked",
             "Details": f"RAM {ram_gib if ram_gib is not None else 'unknown'} / 4 GiB; VRAM {vram_gib if vram_gib is not None else 'unknown'} / 2 GiB; 3 GiB Windows reserve unchanged."},
            {"Check": "Safe next action", "Status": "Available" if lifecycle.start_enabled or lifecycle.stop_enabled else "Required",
             "Details": lifecycle.next_action},
        ]
        sb.dataframe(pd.DataFrame(server_rows), hide_index=True, width="stretch")
        with sb.expander("Verified process identity and attestation details"):
            sb.json({"listener": {key: live_listener.get(key) for key in
                                   ("host", "port", "listening", "pid", "executable_path", "process_create_time_epoch", "inspection_status", "inspection_reason")},
                     "application_child": owned_status.get("process_identity"),
                     "session_owns_lease": owns_session_lease,
                     "runtime_sidecar": sidecar_summary,
                     "runtime_evidence_status": generation_status.get("server_runtime_status"),
                     "runtime_evidence_reason": generation_status.get("server_runtime_reason")})

        start_clicked = sb.button("Start selected local GGUF model", disabled=not lifecycle.start_enabled,
                                  help=lifecycle.start_reason)
        sb.caption("Start unavailable: " + lifecycle.start_reason if not lifecycle.start_enabled
                   else "Start available: " + lifecycle.start_reason)
        if start_clicked:
            st.session_state["vu_gguf_server_action"] = "starting"
            try:
                # Recheck the listener and resource floors immediately before
                # launch. LlamaCppServer.command() independently checks the port
                # and GGUF headers to close the remaining start race.
                fresh_listener = _listener_process_info(server.port)
                if fresh_listener.get("inspection_status", "available") != "available":
                    raise RuntimeError("listener ownership inspection is unavailable")
                if fresh_listener.get("listening"):
                    raise RuntimeError(f"Cannot start another local GGUF server while port {server.port} is occupied by an existing server.")
                fresh_resources = local_resource_snapshot()
                fresh_ram = fresh_resources.get("host_ram_available_gib")
                fresh_vram = fresh_resources.get("gpu_vram_free_gib")
                if fresh_ram is None or float(fresh_ram) < 4.0:
                    raise RuntimeError("available host RAM is unknown or below the required 4 GiB")
                if fresh_resources.get("gpu_available") is not True or fresh_vram is None or float(fresh_vram) < 2.0:
                    raise RuntimeError("CUDA or free VRAM is unavailable or below the required 2 GiB")
                with sb.spinner("Starting the local CPU Qwen server and waiting for its health check…"):
                    start_session_server(st.session_state, server, local_model)
                st.session_state.pop("vu_gguf_server_action", None)
                st.session_state.pop("vu_gguf_last_start_error", None)
                st.success("The selected local server started. Runtime attestation is being rechecked; this does not imply analysis readiness.")
                st.rerun()
            except Exception as exc:
                logging.getLogger(__name__).exception("Local GGUF startup failed")
                st.session_state["vu_gguf_server_action"] = "start_failed"
                safe_error = _safe_local_error_summary(str(exc))
                st.session_state["vu_gguf_last_start_error"] = safe_error
                st.error(f"Server startup failed ({type(exc).__name__}). {safe_error or 'Review the local launcher log for details.'}")

        stop_clicked = sb.button("Stop local GGUF model", disabled=not lifecycle.stop_enabled,
                                 help=lifecycle.stop_reason)
        sb.caption("Stop unavailable: " + lifecycle.stop_reason if not lifecycle.stop_enabled
                   else "Stop available: " + lifecycle.stop_reason)
        if stop_clicked:
            st.session_state["vu_gguf_server_action"] = "stopping"
            try:
                # Revalidate session lease and exact listener/process identity at
                # click time; never signal a PID discovered only from the port.
                fresh_status = server.status()
                fresh_listener = _listener_process_info(server.port)
                fresh_lifecycle = derive_server_lifecycle(
                    process_running=bool(fresh_status.get("running")),
                    process_identity=fresh_status.get("process_identity"),
                    listener=fresh_listener,
                    current_session_owns_server=session_owns_server_lease(st.session_state, server, local_model),
                    runtime_attested=runtime_attested,
                    start_preflight_reasons=start_reasons)
                if not fresh_lifecycle.stop_enabled:
                    raise RuntimeError(fresh_lifecycle.stop_reason)
                release_session_server_lease(st.session_state)
                st.session_state.pop("vu_gguf_server_action", None)
                st.success("This session's verified server lease was released. Other active leases, if any, remain protected.")
                st.rerun()
            except Exception as exc:
                logging.getLogger(__name__).exception("Local GGUF stop request refused or failed")
                st.session_state.pop("vu_gguf_server_action", None)
                st.error(f"Server stop was not completed ({type(exc).__name__}). {_safe_local_error_summary(str(exc))}")
        if st.session_state.get("vu_gguf_last_start_error"):
            sb.error("Last start attempt failed: " + st.session_state["vu_gguf_last_start_error"])
    elif server is not None and selected_gguf_profile and standard_cpu_mode and server.execution_mode == "cpu":
        from src.standard_cpu_policy import (load_cpu_gguf_profile, estimate_cpu_gguf_working_set,
            evaluate_standard_cpu_resources, evaluate_standard_cpu_request_resources,
            verify_cpu_gguf_assets, verify_cpu_gguf_executable)
        cpu_profile = load_cpu_gguf_profile()
        server_status = server.status()
        listener = _listener_process_info(server.port)
        owned = bool(server_status.get("running") and listener.get("listening")
            and listener.get("pid") == (server_status.get("process_identity") or {}).get("pid")
            and listener.get("process_create_time_epoch") == (server_status.get("process_identity") or {}).get("process_create_time_epoch")
            and str(listener.get("executable_path", "")).casefold() == str(server.executable.resolve()).casefold()
            and server._cpu_commandline_valid(listener.get("cmdline")))
        cpu_estimate = estimate_cpu_gguf_working_set(server.model, server.mmproj, cpu_profile)
        start_gate = evaluate_standard_cpu_resources(live_resources)
        smoke_snapshot = local_cpu_resource_snapshot(listener.get("pid") if owned else None)
        smoke_gate = (evaluate_standard_cpu_request_resources(smoke_snapshot,
            server_process_rss_gib=smoke_snapshot.get("server_process_rss_gib")) if owned else
            {"ready":False,"blockers":["verified application-owned server is not running"]})
        receipt = server_status.get("last_successful_cpu_image_smoke") or {}
        receipt_valid = bool(owned and receipt.get("pid") == listener.get("pid")
            and receipt.get("process_create_time_epoch") == listener.get("process_create_time_epoch")
            and receipt.get("model_alias") == server.alias)
        start_reasons = []
        executable_check = verify_cpu_gguf_executable(server.executable, cpu_profile)
        assets_check = verify_cpu_gguf_assets(server.model, server.mmproj, cpu_profile)
        if not executable_check.get("ready"):
            start_reasons.append(executable_check.get("reason", "llama-server executable is not verified"))
        if not assets_check.get("ready"):
            start_reasons.append(assets_check.get("reason", "GGUF assets are not verified"))
        if not start_gate.get("ready"):
            start_reasons.extend(start_gate.get("blockers", []))
        if listener.get("inspection_status", "available") != "available":
            start_reasons.append("port ownership could not be inspected")
        elif listener.get("listening"):
            start_reasons.append("port 8094 is occupied; unknown listeners are never attached to or stopped")
        if server_status.get("running"):
            start_reasons.append("a server process is already associated with this profile")
        start_enabled = not start_reasons
        commit_display = (f"{start_gate.get('system_commit_used_percent'):.1f}% used"
                          if isinstance(start_gate.get("system_commit_used_percent"), (int, float))
                          else "unavailable")
        telemetry_diagnostic = live_resources.get("windows_memory_telemetry_error") or ""
        sb.subheader("Standard CPU Qwen GGUF server")
        sb.caption("This is a separate local CPU profile on 127.0.0.1:8094. It uses zero GPU layers, no projector/KV GPU offload, one parallel request, and does not use CUDA or VRAM readiness. A generated-image smoke is optional troubleshooting; it is not a prerequisite for Analyse.")
        sb.dataframe(pd.DataFrame([
            {"Check":"Executable", "Status":"Verified" if executable_check.get("ready") else "Blocked", "Details":executable_check.get("reason") or executable_check.get("path")},
            {"Check":"Model/projector", "Status":"Verified" if assets_check.get("ready") else "Blocked", "Details":assets_check.get("reason") or "Both exact GGUF SHA-256 identities match."},
            {"Check":"CPU start admission", "Status":"Ready" if start_gate.get("ready") else "Blocked", "Details":f"{live_resources.get('host_ram_available_gib')} GiB available (diagnostic only); Windows commit {commit_display}. {telemetry_diagnostic} Model working-set estimate and 3.00 GiB reserve are informational; only fresh critical OS pressure blocks."},
            {"Check":"Owned endpoint", "Status":"Ready" if owned else ("Not started" if not listener.get("listening") else "Refused"), "Details":f"127.0.0.1:{server.port}; alias {server.alias}; PID {listener.get('pid') or 'none'}; application child ownership required."},
            {"Check":"Image smoke", "Status":"Passed" if receipt_valid else "Optional; not run", "Details":receipt.get("captured_at_utc") or "Optional generated geometric-image troubleshooting check; not required for standard Analyse."},
            {"Check":"Post-load memory safety", "Status":"Ready" if smoke_gate.get("ready") else ("Not running" if not owned else "Blocked"), "Details":"; ".join(smoke_gate.get("blockers", [])) or f"Fresh Windows RAM/commit pressure is acceptable; owned server RSS {smoke_gate.get('server_process_rss_gib')} GiB. No prelaunch RAM floor or provisional model estimate is reapplied."},
        ]), hide_index=True, width="stretch")
        start_clicked = sb.button("Start Standard CPU Qwen server", disabled=not start_enabled,
                                  help="Starts only this application-owned profile after fresh RAM, asset, executable and port checks. " + ("; ".join(start_reasons) if start_reasons else ""),
                                  key="vu_start_standard_cpu_qwen")
        if start_clicked:
            try:
                fresh_listener = _listener_process_info(server.port)
                fresh_resources = local_cpu_resource_snapshot()
                fresh_gate = evaluate_standard_cpu_resources(fresh_resources)
                if fresh_listener.get("inspection_status", "available") != "available" or fresh_listener.get("listening"):
                    raise RuntimeError("port 8094 is occupied or ownership cannot be inspected")
                if not fresh_gate.get("ready"):
                    raise RuntimeError("CPU server start refused: " + "; ".join(fresh_gate.get("blockers", [])))
                if not verify_cpu_gguf_executable(server.executable, cpu_profile).get("ready") or not verify_cpu_gguf_assets(server.model, server.mmproj, cpu_profile).get("ready"):
                    raise RuntimeError("CPU executable/model/projector verification failed immediately before start")
                start_session_server(st.session_state, server, local_model)
                st.success("Standard CPU Qwen server started under this app session. Analyse is available when owned-process, endpoint, asset and fresh RAM checks pass.")
                st.rerun()
            except Exception as exc:
                st.error(f"CPU server start refused or failed: {_safe_local_error_summary(exc)}")

        smoke_clicked = sb.button("Verify CPU image path (one request)", disabled=not (owned and smoke_gate.get("ready") and not receipt_valid),
                                  help="Sends one in-memory generated geometric image to this owned server; no personal or pilot image is used and no retry is made.",
                                  key="vu_smoke_standard_cpu_qwen")
        if smoke_clicked:
            from PIL import ImageDraw
            from src.llama_cpp_backend import LlamaCppVLM
            fresh = local_cpu_resource_snapshot(server.process.pid if server.process else None)
            fresh_gate = evaluate_standard_cpu_request_resources(
                fresh, server_process_rss_gib=fresh.get("server_process_rss_gib"))
            fresh_listener = _listener_process_info(server.port)
            if not fresh_gate.get("ready") or not owned or fresh_listener.get("pid") != listener.get("pid"):
                st.error("CPU image smoke refused: process ownership or fresh RAM admission changed.")
            else:
                test_image = Image.new("RGB", (384, 256), "white")
                draw = ImageDraw.Draw(test_image)
                draw.rectangle((24, 24, 180, 220), fill="blue")
                draw.ellipse((210, 40, 350, 180), fill="orange")
                draw.line((20, 235, 360, 235), fill="black", width=5)
                adapter = LlamaCppVLM(server, GGUF_PROFILES["qwen2.5-vl-3b-cpu"].original_model_id,
                                       family=GGUF_PROFILES["qwen2.5-vl-3b-cpu"].family)
                try:
                    with st.spinner("Sending one generated geometric image to local CPU Qwen…"):
                        response = adapter.generate([test_image], "Describe the visible geometric shapes and their colors.",
                            max_tokens=96, temperature=0, purpose="standard_cpu_image_smoke")
                    new_receipt = server.last_successful_cpu_image_smoke or {}
                    if new_receipt.get("status") == "success":
                        st.session_state["vu_standard_cpu_qwen_smoke_response"] = response.text
                        st.success("The one-request CPU multimodal smoke passed for this owned process.")
                        st.rerun()
                    else:
                        st.error("The model returned, but post-request memory/ownership validation did not pass; Analyse remains blocked.")
                except Exception as exc:
                    st.error(f"CPU image smoke failed without retry: {_safe_local_error_summary(exc)}")
                finally:
                    adapter.unload()
        if st.session_state.get("vu_standard_cpu_qwen_smoke_response"):
            sb.caption("Generated-image CPU smoke response")
            sb.write(st.session_state["vu_standard_cpu_qwen_smoke_response"])
        stop_enabled = bool(owned and session_owns_server_lease(st.session_state, server, local_model))
        stop_clicked = sb.button("Stop Standard CPU Qwen server", disabled=not stop_enabled,
                                  help="Releases only this Streamlit session's lease to its exact owned process.",
                                  key="vu_stop_standard_cpu_qwen")
        if stop_clicked:
            try:
                release_session_server_lease(st.session_state)
                st.session_state.pop("vu_standard_cpu_qwen_smoke_response", None)
                st.success("This session's Standard CPU Qwen server lease was released.")
                st.rerun()
            except Exception as exc:
                st.error(f"Server stop refused: {_safe_local_error_summary(exc)}")
    elif server is not None and selected_gguf_profile and standard_cpu_mode:
        sb.warning("Only the separately configured Qwen3B CPU profile is available in Standard mode; GPU GGUF profiles remain blocked.")

    sb.markdown("**Run configuration summary**")
    sb.write({"generation_model": generation_status.get("display_name", generation_key),
              "generation_model_id": generation_status.get("model_id", cfg.spec(generation_key).model_id),
              "verification_strategy": verification_strategy,
              "verification_model": (generation_status.get("display_name", generation_key)
                                     if verification_strategy == "self" else
                                     (selected_row.get("display_name") if selected_row else None)),
              "verification_model_registry_id": (generation_key if verification_strategy == "self" else verifier_model),
              "generation_readiness": "ready" if generation_ready else "blocked",
              "verification_configuration_readiness": "ready" if verification_config_ready else "blocked",
              "target_inspections_require_tavci_selection": True,
              "verification_changes_E_F_G_selection": False,
              "predictions_are_human_labels": False})
    effort = sb.select_slider("Effort", ["fast", "balanced", "deep"], value="balanced")
    sb.caption(EFFORT_MODES[effort].description)
    sb.header("Budget")
    max_calls = sb.number_input("Max model calls (0 = mode default)", 0, 500, 0)
    max_cost = sb.number_input("Max cost USD (0 = no cap)", 0.0, 100.0, 0.0, 0.1)
    sb.header("Enhancement-aware")
    engineering_preview = analysis_mode == "engineering_preview"
    enh = sb.checkbox("Allow enhancement candidates", not engineering_preview,
                      disabled=engineering_preview,
                      help="Candidates are verified against the ORIGINAL image; ties go to the original. Disabled in the single-image engineering preview.")
    enhancement_policy = sb.selectbox("Enhancement candidate policy", ["when_degraded", "always", "never"],
                                      index=0 if enh else 2, disabled=not enh,
                                      format_func=lambda x: {"never": "Never", "when_degraded": "When quality hints suggest degradation", "always": "Always compare configured candidates"}[x],
                                      help="Controls candidate captioning and selection independently of four-view TAVCI analysis.")
    enhancement_extra_calls = sb.number_input("Enhancement extra-call budget", 0, 50, 4, 1,
                                              disabled=not enh or enhancement_policy == "never",
                                              help="Extra calls reserved for enhancement captions and original-image claim checks.")
    tavci = sb.checkbox("Run four-view TAVCI analysis", bool(standard_cpu_mode and verification_strategy == "self"), disabled=engineering_preview,
                        help="Separately analyzes cross-view claim changes and targeted original-image inspections; required for the Standard/self caption-improvement extension and does not change research-runner conditions.")
    tavci_transforms = sb.multiselect("TAVCI transformations",
                                      ["denoised", "sharpened", "brightness_contrast", "gamma"],
                                      default=["denoised", "sharpened", "brightness_contrast", "gamma"],
                                      disabled=not tavci)
    tavci_targets = sb.number_input("TAVCI targeted claims", 0, 20, 4, 1, disabled=not tavci)
    tavci_extra_calls = sb.number_input("TAVCI extra model-call budget", 0, 50, 6, 1, disabled=not tavci,
                                        help="Additional calls reserved for selected transformation captions and targeted checks. The global budget still caps all calls.")
    tavci_grounder = sb.checkbox("Use configured grounder for targeted localization", True, disabled=not tavci)
    tavci_ocr = sb.checkbox("Use configured OCR for text claims", False, disabled=not tavci)
    development_execution_profile = "full_evidence_enabled"
    if standard_cpu_mode and verification_strategy == "self" and tavci:
        development_execution_profile = sb.selectbox(
            "Standard CPU development path",
            ["qwen_only_lightweight", "full_evidence_enabled"], index=0,
            format_func=lambda value: {"qwen_only_lightweight": "Qwen-only lightweight",
                                       "full_evidence_enabled": "Full evidence-enabled"}[value],
            help=("Qwen-only keeps the original and transformed-image caption calls, structured text extraction, "
                  "and original-image self-assessment, while skipping detector grounding, crop/tile preparation, "
                  "specialists and model-based task routing. Self-assessment remains model-assisted, not independent. "
                  "Full evidence-enabled keeps the selected effort mode's optional auxiliary stages."))
        if development_execution_profile == "qwen_only_lightweight":
            sb.caption("Auxiliary detectors, crop/tile views, OCR/specialists and model-based routing are skipped for this development run; the TAVCI transformations and original-image Qwen self-assessment remain enabled.")
    sb.divider()
    sb.subheader("Phase 30 Experimental Learned Modules")
    phase29_available_mode = analysis_mode == "standard" and backend.startswith("Configured")
    phase29_mode = sb.selectbox(
        "Learned module mode", ["off", "da_only", "crn_only", "combined"], index=0,
        format_func=lambda value: {"off": "Off (original TAVCI)", "da_only": "DA-CNN only",
                                   "crn_only": "CRN only", "combined": "DA-CNN + CRN"}[value],
        key="vu_phase29_learned_mode", disabled=not phase29_available_mode,
        help="Modules can be tested independently. Every mode keeps original-image verification as the claim-admission gate.")
    phase29_use_da = phase29_mode in {"da_only", "combined"}
    phase29_use_crn = phase29_mode in {"crn_only", "combined"}
    project_root = Path(__file__).resolve().parents[1]
    default_da_checkpoint = os.environ.get(
        "TAVCI_DA_CNN_CHECKPOINT", str(project_root / "research" / "TAVCI_Deep_Learning" / "checkpoints" / "phase28" / "dacnn_measured" / "best.pt"))
    default_crn_checkpoint = os.environ.get(
        "TAVCI_CRN_CHECKPOINT", str(project_root / "research" / "TAVCI_Deep_Learning" / "checkpoints" / "phase30" / "crn_natural_caption_ai_weak" / "best.pt"))
    phase29_da_path = sb.text_input("DA-CNN checkpoint", default_da_checkpoint,
                                    key="vu_phase27_da_checkpoint", disabled=not phase29_use_da)
    phase29_crn_path = sb.text_input("CRN checkpoint", default_crn_checkpoint,
                                     key="vu_phase27_crn_checkpoint", disabled=not phase29_use_crn)
    phase29_allow_experimental = sb.checkbox(
        "Allow ineligible or uncalibrated checkpoints for software experiments", False,
        key="vu_phase29_allow_experimental", disabled=phase29_mode == "off",
        help="Schema, model-kind, tensor, and feature compatibility checks still apply. Scores remain marked uncalibrated where applicable.")
    phase29_benefit_threshold = sb.number_input("Minimum predicted enhancement benefit", -1.0, 1.0, 0.0, 0.01,
                                                 key="vu_phase27_benefit_threshold", disabled=not phase29_use_da,
                                                 help="Benefits are predicted score deltas, not probabilities. Empty recommendation means keep the original view.")
    if phase29_mode != "off":
        sb.caption("DA-CNN selects optional transformation views. CRN ranks claims for inspection. Existing original-image evidence remains the claim-admission gate. Experimental modes are unavailable in Demo and Official Research.")
    sb.subheader("Phase 28 Research Feature Collection")
    phase28_collect_available = analysis_mode == "standard" and backend.startswith("Configured")
    sb.checkbox("Collect unlabeled CRN features", False, key="vu_phase28_collect_crn_features",
                disabled=not phase28_collect_available,
                help="Runs standard four-view TAVCI and exports pre-inspection features without loading a CRN checkpoint. Labels still require independent review.")
    default_phase28_da = str(project_root / "research" / "TAVCI_Deep_Learning" / "checkpoints" / "da_cnn_measured" / "best.pt")
    sb.text_input("Optional eligible DA-CNN checkpoint", os.environ.get("TAVCI_DA_CNN_CHECKPOINT", default_phase28_da),
                  key="vu_phase28_da_checkpoint", disabled=not phase28_collect_available,
                  help="Leave empty or point to an eligible measured-benefit checkpoint. Without one, degradation inputs are explicitly marked unknown.")
    hint = sb.selectbox("Image type (optional)", ["auto", "photo", "document", "chart", "diagram", "table", "screenshot", "artwork"], disabled=engineering_preview)
    use_writer = sb.checkbox("Rephrase with writer model", False, disabled=engineering_preview,
                             help="The writer gets no image; its text is rejected if it adds anything unverified.")
    return (analysis_mode, preview_consent, backend, standard_cpu_mode, reg_mode, effort, int(max_calls), float(max_cost), enh, enhancement_policy,
            int(enhancement_extra_calls), tavci,
            tavci_transforms, int(tavci_targets), int(tavci_extra_calls), tavci_grounder,
            tavci_ocr, development_execution_profile, hint, use_writer, cfg, local_model, quantization, reserve_gb,
            cpu_offload, verifier_model, verification_strategy,
            verification_config_ready, generation_ready, verification_details,
            generation_status, verifier_rows, optional_provider_status, validation_reasons,
            live_resources, live_listener, server)


analysis_mode, preview_consent, backend, standard_cpu_mode, reg_mode, effort, max_calls, max_cost, enh, enhancement_policy, enhancement_extra_calls, tavci, tavci_transforms, tavci_targets, tavci_extra_calls, tavci_grounder, tavci_ocr, development_execution_profile, hint, use_writer, cfg, local_model, quantization, reserve_gb, cpu_offload, verifier_model, verification_strategy, verification_config_ready, generation_ready, verification_details, generation_status, verifier_rows, optional_provider_status, validation_reasons, live_resources, live_listener, server = sidebar()
phase29_mode = str(st.session_state.get("vu_phase29_learned_mode", "off"))
phase29_use_da = phase29_mode in {"da_only", "combined"} and analysis_mode == "standard" and backend.startswith("Configured")
phase29_use_crn = phase29_mode in {"crn_only", "combined"} and analysis_mode == "standard" and backend.startswith("Configured")
phase29_allow_experimental = bool(st.session_state.get("vu_phase29_allow_experimental", False))
phase27_enabled = phase29_use_crn
phase27_da_path = str(st.session_state.get("vu_phase27_da_checkpoint", ""))
phase27_crn_path = str(st.session_state.get("vu_phase27_crn_checkpoint", ""))
phase27_benefit_threshold = float(st.session_state.get("vu_phase27_benefit_threshold", 0.0))
phase28_collect_features = bool(st.session_state.get("vu_phase28_collect_crn_features", False)
                                and analysis_mode == "standard" and backend.startswith("Configured"))
phase28_da_path = str(st.session_state.get("vu_phase28_da_checkpoint", "")).strip()
def _checkpoint_signature(value):
    try:
        stat = Path(value).stat()
        return f"{stat.st_size}:{stat.st_mtime_ns}"
    except OSError:
        return "missing"
phase27_checkpoint_signature = (phase29_mode + ":" + _checkpoint_signature(phase27_da_path) + ":" +
                                _checkpoint_signature(phase27_crn_path) + f":experimental={phase29_allow_experimental}") if phase29_mode != "off" else "off"
selected_verifier_status = next((row for row in verifier_rows
                                 if row.get("registry_key") == verifier_model), None)
run_mode = effort

st.subheader("Verification model readiness")
st.caption("The registry separates model support, local installation, adapter compatibility and current hardware readiness. Diagnostics inspect local files, current resources, process identity and loopback health; they do not load model weights or run inference.")
readiness_columns = ["Model", "Model ID", "Family", "Size", "Quantization", "Verification adapter", "Local installation",
                     "Image input", "Backend", "Hardware readiness", "Availability", "Readiness details"]
readiness_table = [{
    "Model": row.get("display_name", row.get("registry_key", "unknown")),
    "Model ID": row.get("model_id", ""),
    "Family": row.get("family", "unknown"),
    "Size": row.get("parameter_size") or "Unknown",
    "Quantization": row.get("quantization") or "Not applicable / unknown",
    "Verification adapter": row.get("verification_adapter_status", "Unknown"),
    "Local installation": row.get("local_installation_status", row.get("installation_status", "Unknown")),
    "Image input": row.get("image_input_status", "Supported" if row.get("supports_image_input") else "Unsupported"),
    "Backend": row.get("backend_name", row.get("supported_backend", "Unknown")),
    "Hardware readiness": row.get("hardware_readiness", "Unknown"),
    "Availability": row.get("availability", "Unavailable"),
    "Readiness details": row.get("readiness_reason") or row.get("reason") or "No additional blocker reported.",
} for row in verifier_rows]
st.dataframe(pd.DataFrame(readiness_table, columns=readiness_columns), hide_index=True, width="stretch")
if not verifier_rows:
    st.info("No image-capable models were returned by the configured registry. Check the registry configuration.")
for row in verifier_rows:
    with st.expander(f"Diagnostics · {row.get('display_name', row.get('registry_key', 'Unknown model'))}"):
        st.write({
            "registry_id": row.get("registry_key"),
            "registered_model_id": row.get("model_id"),
            "family": row.get("family"),
            "architecture": row.get("architecture"),
            "size": row.get("parameter_size"),
            "quantization": row.get("quantization"),
            "revision": row.get("resolved_snapshot_revision") or row.get("revision"),
            "expected_local_identifier": row.get("expected_local_model_identifier", row.get("model_id")),
            "expected_cache_path": row.get("expected_local_checkpoint_path"),
            "resolved_checkpoint_path": row.get("resolved_local_checkpoint_path"),
            "verification_adapter_id": row.get("verification_adapter_id"),
            "verification_adapter_status": row.get("verification_adapter_status", "Unknown"),
            "resolved_adapter_compatibility": row.get("adapter_compatibility"),
            "required_runtime_packages": row.get("required_runtime_packages", []),
            "package_availability": row.get("runtime_package_availability", {}),
            "installation_status": row.get("local_installation_status", row.get("installation_status", "Unknown")),
            "resource_requirements_and_readings": row.get("resource_requirements", {}),
            "server_pid_and_process_identity": row.get("server_process_identity", {}),
            "endpoint_health_and_alias": row.get("endpoint_health_status", "Not established"),
            "runtime_attestation_status": row.get("server_runtime_status", "Not applicable"),
            "runtime_attestation_reason": row.get("server_runtime_reason", ""),
            "runtime_attestation_path": row.get("attestation_path"),
            "cuda_runtime_evidence": row.get("server_runtime_evidence", {}),
            "model_integrity": row.get("model_integrity", {}),
            "projector_integrity": row.get("projector_integrity", {}),
            "hardware_readiness": row.get("hardware_readiness", "Unknown"),
            "compatibility_status": row.get("compatibility_status", "Unknown"),
            "final_decision": row.get("availability", "Unavailable"),
            "reason": row.get("readiness_reason") or row.get("reason") or "No additional blocker reported.",
        })

with st.expander("Dependency requirements", expanded=False):
    st.markdown("**A. General Visual Understanding**")
    st.markdown("- Pillow is required to decode uploaded images safely.\n"
                "- CLIP is an optional image-text similarity evidence provider used by claim assessment; it is not a claim-verification VLM.\n"
                "- OWLv2 is an optional detector used to provide object boxes/grounding when available. It does not enable cross-model verification.\n"
                "- OCR is optional and is only needed when an OCR provider is configured and its feature is enabled.\n"
                "- Missing CLIP or OWLv2 does not make the selected caption generator appear installed; these providers can be absent while the generation and target-verification paths remain available.")
    for key in ("clip-b32", "owlv2"):
        provider = optional_provider_status.get(key, {})
        package_status = provider.get("required_packages", {})
        st.write({"optional_provider": provider.get("display_name", key),
                  "model_id": provider.get("model_id", CATALOG[key].model_id),
                  "local_installation": provider.get("installation_status", "Unknown"),
                  "packages": package_status,
                  "note": provider.get("reason") or "Local checkpoint found; runtime weights are lazy and were not loaded."})

    st.markdown("**B. Caption generation**")
    generation_spec = cfg.spec(local_model if reg_mode == "local" else "blip-base")
    if generation_spec.kind in {"hf_local", "blip"}:
        st.markdown(f"The selected `{generation_spec.display_name or generation_spec.key}` uses its local checkpoint, image processor/tokenizer, and the package set shown below. Quantized Transformers loading additionally requires working bitsandbytes and Accelerate. Checks do not load weights.")
        st.write({"selected_model_id": generation_spec.model_id,
                  "backend": generation_status.get("backend_name", generation_spec.kind),
                  "required_packages": generation_status.get("required_runtime_packages", []),
                  "package_availability": generation_status.get("runtime_package_availability", {}),
                  "installation": generation_status.get("local_installation_status", generation_status.get("installation_status")),
                  "hardware_readiness": generation_status.get("hardware_readiness", "Unknown"),
                  "reason": generation_status.get("readiness_reason") or generation_status.get("reason")})
    elif generation_spec.kind == "llama_cpp":
        st.markdown("The GGUF generator requires its configured llama-server executable, Qwen GGUF, multimodal projector, and explicitly running loopback endpoint. PyTorch/Transformers are not required for llama.cpp inference.")
        st.write({"backend": "llama.cpp local", "executable": generation_status.get("executable_path"),
                  "model_path": generation_status.get("local_model_path"),
                  "projector_path": generation_status.get("projector_path"),
                  "server_running": generation_status.get("server_running", False),
                  "hardware_readiness": generation_status.get("hardware_readiness", "Unknown"),
                  "reason": generation_status.get("readiness_reason") or generation_status.get("reason")})

    st.markdown("**C. Verification**")
    if verification_strategy == "self":
        self_ram_floor = (None if standard_cpu_mode else
            (generation_status.get("resource_requirements") or {}).get(
                "minimum_available_ram_gib", (generation_status.get("resource_requirements") or {}).get(
                    "minimum_available_ram_gib_for_verification", 4.0)))
        if not standard_cpu_mode and (type(self_ram_floor) not in (int, float)
                or not math.isfinite(float(self_ram_floor)) or float(self_ram_floor) <= 0):
            self_ram_floor = 4.0
        device_requirement = ("GPU/VRAM not required for CPU execution" if standard_cpu_mode
                              else "2.0 GiB free VRAM for GPU execution")
        if standard_cpu_mode and generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu":
            st.markdown("Self-verification reuses the generation instance for both generation and selected-claim inspection. Standard CPU has no fixed available-RAM floor or estimate-based gate; fresh Windows pressure telemetry remains protective, and actual allocation failures are reported. CPU execution; GPU/VRAM not required.")
        else:
            st.markdown(("Self-verification reuses the generation instance. Standard CPU RAM estimates and the 3.0 GiB reserve are informational; fresh critical OS pressure and actual allocation failures remain visible. GPU/VRAM is not used." if standard_cpu_mode else
                         f"Self-verification reuses the generation instance and therefore uses the same backend, local files, packages and device. No second checkpoint is loaded. The active minimum is {float(self_ram_floor):.1f} GiB available RAM; {device_requirement}. Other model and research policies remain separately configured."))
        st.write({"strategy": "self", "verification_model": generation_status.get("display_name", generation_spec.display_name),
                  "readiness": generation_status.get("readiness_status", "Unknown"),
                  "reason": generation_status.get("readiness_reason") or generation_status.get("reason")})
    else:
        selected_diag = next((row for row in verifier_rows if row.get("registry_key") == verifier_model), None)
        st.markdown("Cross-model verification requires a distinct installed local image VLM and compatible structured-claim adapter. In Standard CPU, caption generation and selection finish first; the application then releases only its exactly owned Qwen server or local generator, confirms release, checks fresh critical OS pressure, and loads the explicitly selected verifier for original-image claim inspection. It never falls back to self-verification. Official Research keeps its independent CUDA gates. CLIP or OWLv2 alone cannot enable this path.")
        st.write({"strategy": "cross_model", "selected_verifier": selected_diag.get("display_name") if selected_diag else None,
                  "required_packages": selected_diag.get("required_runtime_packages", []) if selected_diag else ["torch", "transformers", "huggingface_hub", "Pillow"],
                  "package_availability": selected_diag.get("runtime_package_availability", {}) if selected_diag else {},
                  "hardware_gates": ({"minimum_available_ram_gib": None,
                                      "memory_estimates_are_admission_gates": False,
                                      "critical_os_pressure_percent": 95.0,
                                      "sequential_model_loading": True}
                                     if standard_cpu_mode else
                                     {"minimum_available_ram_gib": 4.0, "minimum_free_vram_gib": 2.0}),
                  "readiness": selected_diag.get("readiness_status", "No verifier selected") if selected_diag else "No verifier selected",
                  "reason": (selected_diag.get("readiness_reason") or selected_diag.get("reason")) if selected_diag else "Select a model listed as Selectable in the table above."})

# ----------------------------------------------------------------------------- toolbox
toolbox_failure = None
toolbox_state = "Ready"
toolbox_details = "Configured execution path constructed."
if backend.startswith("Demo"):
    st.warning("DEMO MODE: scripted test doubles. Every result below is SIMULATED and must not be cited.")
    tb = demo_toolbox(UsageTracker(max_calls or None, max_cost or None))
    if verification_strategy == "self":
        tb.verifier = tb.generator
        tb.verification_strategy = "self"
        tb.verification_prompt_version = "original-atomic-claim-verification-v2.0.0"
    report = None
elif generation_ready and verification_config_ready:
    if standard_cpu_mode and verification_strategy == "self":
        phase26_policy = load_development_caption_policy()
        cfg.verification_prompt_version = phase26_policy["verification"]["prompt_version"]
        cfg.max_calls = min(int(max_calls or phase26_policy["reconstruction"]["max_model_calls_per_image"]),
                            phase26_policy["reconstruction"]["max_model_calls_per_image"])
    else:
        cfg.max_calls = max_calls or None
    cfg.max_cost_usd = max_cost or None
    try:
        tb, report = build_toolbox(cfg)
        if tb is not None and standard_cpu_mode:
            tb.standard_cpu_mode = True
            tb.verification_sequential_loading = True
            if verification_strategy == "cross_model":
                from src.standard_cpu_lifecycle import (release_local_generator_for_verifier,
                    release_owned_qwen_for_verifier)
                if generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu":
                    tb.standard_cpu_sequential_release = lambda active_tb: release_owned_qwen_for_verifier(
                        active_tb, st.session_state, server, local_model)
                else:
                    tb.standard_cpu_sequential_release = lambda active_tb: release_local_generator_for_verifier(active_tb)
    except Exception as exc:  # surface configuration failures as blocked readiness
        tb, report = None, None
        logging.getLogger(__name__).exception("Configured model toolbox construction failed")
        toolbox_failure = {"stage": "toolbox_construction", "error_category": type(exc).__name__,
                           "model_id": str(generation_status.get("registry_key") or local_model),
                           "explanation": f"Toolbox construction failed ({type(exc).__name__}); detailed diagnostics were written to the application log.",
                           "corrective_action": "Review the local model status and application log, then refresh readiness."}
    with st.expander("Model status", expanded=tb is None):
        if report is not None:
            logging.getLogger(__name__).info("Toolbox readiness report: %s", report.to_dict())
            role_rows = [r.to_dict() for r in report.roles]
            for role_row in role_rows:
                for field in ("reason", "needs_user_action"):
                    if role_row.get(field):
                        role_row[field] = _safe_local_error_summary(role_row[field])
            st.dataframe(pd.DataFrame(role_rows), width="stretch", hide_index=True)
            if report.hardware:
                st.caption("Hardware estimates use the largest checkpoint tensor and configured model profile. Measurements are sampled separately during inference.")
                st.json(report.hardware)
            for role in report.roles:
                if role.hardware:
                    with st.expander(f"Hardware preflight: {role.role} — {role.model}", expanded=not role.hardware.get("can_load", True)):
                        st.json(role.hardware)
            for m in report.messages:
                st.caption(f"Model readiness: {_safe_local_error_summary(m)}")
            if tb is None:
                toolbox_failure = report.failure or {
                    "stage": "model_initialization", "error_category": "model_unavailable",
                    "model_id": next((row.model for row in report.roles if row.role in {"generator", "verifier"}), local_model),
                    "explanation": report.messages[0] if report.messages else "The configured model path did not become available.",
                    "corrective_action": "Resolve the role-specific status above and refresh readiness; no model fallback is performed."}
else:
    tb, report = None, None
    if not generation_ready:
        toolbox_failure = {"stage": "preflight", "error_category": "generation_model_blocked",
                           "model_id": str(generation_status.get("registry_key") or local_model),
                           "explanation": "Toolbox construction was not attempted because generation-model readiness failed.",
                           "corrective_action": "Resolve the specific generation-model blocker shown above; CUDA and runtime-attestation gates must not be bypassed."}
    elif not verification_config_ready:
        toolbox_failure = {"stage": "preflight", "error_category": "verification_configuration_blocked",
                           "model_id": str(verifier_model or generation_status.get("registry_key") or local_model),
                           "explanation": "Toolbox construction was not attempted because the verification configuration is invalid.",
                           "corrective_action": "Correct the verification strategy or explicit verifier selection shown above."}

if not backend.startswith("Demo") and tb is None:
    if toolbox_failure:
        is_preflight = toolbox_failure.get("stage") == "preflight"
        toolbox_state = "Not attempted" if is_preflight else "Construction failed"
        if is_preflight:
            if toolbox_failure.get("error_category") == "generation_model_blocked":
                toolbox_details = ("Not attempted because generation-model readiness failed. "
                                   "See the Generation model and CUDA runtime attestation rows above.")
            else:
                toolbox_details = ("Not attempted because verification configuration is invalid. "
                                   "See the Verification strategy row above.")
            # The underlying readiness reason is already in validation_reasons.
            # Repeating it here made the analysis error panel misleading.
        else:
            explanation = toolbox_failure.get("explanation", "Toolbox readiness is blocked.")
            action = toolbox_failure.get("corrective_action", "")
            toolbox_details = _safe_local_error_summary(explanation + (" Next action: " + action if action else ""))
            validation_reasons.append(_safe_local_error_summary(explanation))
    else:
        toolbox_state = "Blocked"
        toolbox_details = "A valid model preflight is required before toolbox construction."

# ----------------------------------------------------------------------------- input
is_engineering_preview = analysis_mode == "engineering_preview"
up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp", "bmp"],
                      max_upload_size=50,
                      disabled=is_engineering_preview,
                      help="Images are processed locally. Maximum encoded file size: 50 MiB; maximum decoded size: 40 megapixels.")
col_a, col_b = st.columns([1, 3])
use_sample = col_a.button("Load pinned engineering image" if is_engineering_preview else "Use a sample image")
if use_sample:
    st.session_state.pop("vu_result", None)
    st.session_state.pop("vu_preview_result", None)
    try:
        st.session_state["vu_bytes"] = (load_preview_image_bytes() if is_engineering_preview else sample_image_bytes())
        st.session_state["vu_image_source"] = "engineering_preview" if is_engineering_preview else "sample"
    except (OSError, ValueError) as exc:
        st.session_state.pop("vu_bytes", None)
        st.error(f"Pinned Engineering Preview image is unavailable or failed integrity validation: {type(exc).__name__}.")
if up is not None:
    suffix = Path(up.name).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        st.session_state.pop("vu_result", None)
        st.session_state.pop("vu_bytes", None)
        message = f"Unsupported image format '{suffix or '(no extension)'}'. Supported: JPG, JPEG, PNG, BMP, WEBP."
        _render_analysis_readiness(generation_status, verification_strategy, verification_config_ready, generation_ready,
                                   "Invalid format", live_resources,
                                   [*validation_reasons, message], demo=backend.startswith("Demo"),
                                   toolbox_ready=tb is not None, selected_verifier=verifier_model,
                                   verifier_rows=verifier_rows, verification_details=verification_details,
                                   toolbox_state=toolbox_state, toolbox_details=toolbox_details)
        st.stop()
    uploaded_bytes = up.getvalue()
    upload_signature = hashlib.sha1(uploaded_bytes).hexdigest() + ":" + up.name
    is_new_upload = upload_signature != st.session_state.get("vu_upload_signature")
    if is_new_upload:
        st.session_state["vu_upload_signature"] = upload_signature
        st.session_state["vu_image_source"] = "upload"
    if is_new_upload and uploaded_bytes != st.session_state.get("vu_bytes"):
        st.session_state.pop("vu_result", None)
        st.session_state.pop("vu_preview_result", None)
        st.session_state["vu_bytes"] = uploaded_bytes
data = st.session_state.get("vu_bytes")
if is_engineering_preview and data is not None and not is_approved_preview_image(data):
    st.session_state.pop("vu_bytes", None)
    st.session_state.pop("vu_preview_result", None)
    data = None
    st.error("Engineering Preview accepts only the pinned deterministic geometric image. Load that image using the button above.")
if data is None:
    st.info("Upload an image to begin.")
    _render_analysis_readiness(generation_status, verification_strategy, verification_config_ready, generation_ready,
                               "Not provided", live_resources,
                               [*validation_reasons, "Upload a valid image before analysis."],
                               demo=backend.startswith("Demo"), toolbox_ready=tb is not None,
                               selected_verifier=verifier_model, verifier_rows=verifier_rows,
                               verification_details=verification_details,
                               toolbox_state=toolbox_state, toolbox_details=toolbox_details)
    st.stop()
try:
    image = load_image(io.BytesIO(data))
except ImageLoadError as e:
    _render_analysis_readiness(generation_status, verification_strategy, verification_config_ready, generation_ready,
                               "Invalid upload", live_resources,
                               [*validation_reasons, str(e)], demo=backend.startswith("Demo"),
                               toolbox_ready=tb is not None, selected_verifier=verifier_model,
                               verifier_rows=verifier_rows, verification_details=verification_details,
                               toolbox_state=toolbox_state, toolbox_details=toolbox_details)
    st.stop()
development_fingerprint = (development_source_fingerprint() if standard_cpu_mode and
                            verification_strategy == "self" else None)
phase28_da_signature = _checkpoint_signature(phase28_da_path) if phase28_collect_features and phase28_da_path else "unknown"
key = hashlib.sha1(data).hexdigest()[:10] + f"{run_mode}{reg_mode}{backend}{enh}{enhancement_policy}{enhancement_extra_calls}{tavci}{tavci_transforms}{tavci_targets}{tavci_extra_calls}{tavci_grounder}{tavci_ocr}{development_execution_profile}{hint}{use_writer}{local_model}{quantization}{reserve_gb}{cpu_offload}{verification_strategy}{verifier_model}{phase27_enabled}{phase27_da_path}{phase27_crn_path}{phase27_benefit_threshold}{phase27_checkpoint_signature}{phase28_collect_features}{phase28_da_path}{phase28_da_signature}"
key += f":analysis_mode={analysis_mode}"
key += f":development_source={development_fingerprint.get('fingerprint') if development_fingerprint else 'not-selected'}"
st.image(image, caption=f"Original ({image.width}x{image.height})", width=420)

analysis_blockers = list(validation_reasons)
if phase29_use_da or phase29_use_crn:
    if phase29_use_da and not tavci:
        st.info("The DA-CNN selects the TAVCI view transformations for this run.")
    if not Path(phase27_da_path).is_file():
        if phase29_use_da:
            analysis_blockers.append("DA-CNN checkpoint file is missing.")
    if phase29_use_crn and not Path(phase27_crn_path).is_file():
        analysis_blockers.append("CRN checkpoint file is missing.")
if standard_cpu_mode:
    if generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu":
        qwen_pid = generation_status.get("server_pid")
        if qwen_pid:
            request_resources = local_cpu_resource_snapshot(qwen_pid)
            cpu_gate = evaluate_standard_cpu_request_resources(
                request_resources, server_process_rss_gib=request_resources.get("server_process_rss_gib"))
        else:
            # Prelaunch snapshots have no server RSS by design. Do not apply
            # the post-load owned-process gate until an owned PID exists.
            cpu_gate = evaluate_standard_cpu_resources(live_resources)
    else:
        cpu_operation_delta = (generation_status.get("resource_requirements") or {}).get(
            "estimated_complete_operation_system_ram_delta_gb", 0.0)
        if verification_strategy == "cross_model":
            verifier_operation_delta = ((selected_verifier_status or {}).get("resource_requirements") or {}).get(
                "estimated_complete_operation_system_ram_delta_gb")
            if (isinstance(cpu_operation_delta, (int, float)) and math.isfinite(float(cpu_operation_delta))
                    and isinstance(verifier_operation_delta, (int, float))
                    and math.isfinite(float(verifier_operation_delta))):
                cpu_operation_delta = float(cpu_operation_delta) + float(verifier_operation_delta)
            else:
                cpu_operation_delta = None
        cpu_gate = evaluate_standard_cpu_model_resources(live_resources,
            expected_operation_ram_gib=(float(cpu_operation_delta)
                if isinstance(cpu_operation_delta, (int, float)) else 0.0))
        if verification_strategy == "cross_model" and cpu_operation_delta is None:
            cpu_gate = {**cpu_gate, "ready": False,
                        "blockers": [*cpu_gate.get("blockers", []),
                                     "cross-model operation RAM estimate is unavailable"]}
    if not cpu_gate.get("ready"):
        analysis_blockers.extend(cpu_gate.get("blockers", ["Standard CPU RAM admission failed"]))
if is_engineering_preview:
    if not backend.startswith("Configured"):
        analysis_blockers.append("Engineering Preview requires the configured local Qwen backend; scripted Demo output is not accepted.")
    if not is_approved_preview_image(data):
        analysis_blockers.append("Engineering Preview requires the pinned deterministic geometric image.")
    if not preview_consent:
        analysis_blockers.append("Explicit one-image non-research inference authorization has not been checked.")
elif analysis_mode == "official_research" and not generation_status.get("runnable_for_generation"):
    analysis_blockers.append("Official Research Analyse requires accepted current v4 runtime evidence and explicit exact-fingerprint approval.")
if tb is None and not backend.startswith("Demo") and not analysis_blockers:
    analysis_blockers.append("toolbox construction was not attempted or did not produce a configured execution path")
analysis_ready = bool(tb is not None and generation_ready and verification_config_ready and not analysis_blockers)
_render_analysis_readiness(generation_status, verification_strategy, verification_config_ready, generation_ready,
                           "Ready", live_resources, analysis_blockers,
                           demo=backend.startswith("Demo"), toolbox_ready=tb is not None,
                           selected_verifier=verifier_model, verifier_rows=verifier_rows,
                           verification_details=verification_details,
                           toolbox_state=toolbox_state, toolbox_details=toolbox_details)

if st.button("Run Engineering Preview" if is_engineering_preview else "Analyse", type="primary", disabled=not analysis_ready):
    preview = is_engineering_preview
    with st.spinner("Inspecting..."):
        standard_cpu_lock_acquired = False
        try:
            deep_learning_controller = None
            deep_learning_degradation = None
            phase28_degradation = {}
            selected_tavci_transforms = tuple(tavci_transforms)
            if phase29_mode == "combined" and phase29_use_da and phase29_use_crn:
                from research.TAVCI_Deep_Learning.integration import DeepLearningTAVCI
                deep_learning_controller = DeepLearningTAVCI.from_checkpoints(
                    phase27_da_path, phase27_crn_path, device="cpu",
                    benefit_threshold=phase27_benefit_threshold,
                    allow_ineligible=phase29_allow_experimental,
                    allow_uncalibrated=phase29_allow_experimental,
                    allow_unmeasured_benefits=phase29_allow_experimental)
                deep_learning_degradation = deep_learning_controller.analyze_degradation(image)
                selected_tavci_transforms = tuple(deep_learning_degradation["recommended_tavci_transformations"])
            elif phase29_mode == "crn_only" and phase29_use_crn:
                from research.TAVCI_Deep_Learning.integration import CRNInference
                deep_learning_controller = CRNInference.from_checkpoint(
                    phase27_crn_path, device="cpu", allow_ineligible=phase29_allow_experimental,
                    allow_uncalibrated=phase29_allow_experimental)
            elif phase29_use_da:
                from research.TAVCI_Deep_Learning.integration import DAInference
                da_inference = DAInference.from_checkpoint(
                    phase27_da_path, device="cpu", benefit_threshold=phase29_benefit_threshold,
                    allow_ineligible=phase29_allow_experimental,
                    allow_unmeasured_benefits=phase29_allow_experimental)
                deep_learning_degradation = da_inference.analyze_degradation(image)
                phase28_degradation = deep_learning_degradation
                selected_tavci_transforms = tuple(deep_learning_degradation["recommended_tavci_transformations"])
            if phase29_use_crn and deep_learning_controller is not None:
                crn_checkpoint = getattr(deep_learning_controller, "crn_checkpoint", {})
                crn_metadata = crn_checkpoint.get("dataset_metadata", {}) if isinstance(crn_checkpoint, dict) else {}
                crn_label_sources = crn_metadata.get("label_sources") or []
                if crn_metadata.get("benchmark_only"):
                    st.warning("This CRN was trained on corrected RePOPE object-existence questions. Its score is benchmark-only and does not estimate natural-caption claim reliability.")
                elif "ai_visual_annotator_phase30" in crn_label_sources:
                    with st.expander("CRN model details", expanded=False):
                        st.caption("Phase 30 checkpoint trained from AI visual annotations as weak supervision. Scores are experimental and have not been validated against independent human labels.")
            if phase28_collect_features and phase28_da_path and Path(phase28_da_path).is_file() and not phase29_use_da:
                from research.TAVCI_Deep_Learning.integration import DAInference
                da_inference = DAInference.from_checkpoint(phase28_da_path, device="cpu")
                phase28_degradation = da_inference.analyze_degradation(image)
            if phase28_collect_features and not phase29_use_da:
                selected_tavci_transforms = tuple(tavci_transforms) if tavci else (
                    "denoised", "sharpened", "brightness_contrast", "gamma")
            ucfg = UnderstandingConfig(mode=run_mode, category_hint=None if hint == "auto" else hint,
                                       enable_enhancement=enh and not preview and not phase29_use_da,
                                       use_writer=use_writer and not preview,
                                       enhancement_candidate_policy=enhancement_policy if enh and not preview and not phase29_use_da else "never",
                                       enhancement_extra_call_budget=int(enhancement_extra_calls) if enh and not preview and not phase29_use_da else 0,
                                       enable_tavci=(tavci or phase29_use_da or phase29_use_crn or phase28_collect_features) and not preview,
                                       tavci_transformations=selected_tavci_transforms,
                                       tavci_targeted_claim_limit=tavci_targets,
                                       tavci_extra_call_budget=tavci_extra_calls,
                                       tavci_use_grounder=tavci_grounder, tavci_use_ocr=tavci_ocr,
                                       verification_strategy=verification_strategy,
                                       verification_model_id=verifier_model,
                                       verification_prompt_version=cfg.verification_prompt_version,
                                       verification_sequential_model_loading=cfg.sequential_model_loading,
                                       development_caption_reconstruction=bool(standard_cpu_mode and
                                                                                verification_strategy == "self" and (tavci or phase29_use_da or phase29_use_crn)),
                                       development_execution_profile=development_execution_profile,
                                       analysis_input_signature=key,
                                       deep_learning_ranker=deep_learning_controller,
                                       collect_crn_features=phase28_collect_features and not phase29_use_crn,
                                       crn_degradation_context=phase28_degradation)
            if standard_cpu_mode:
                standard_cpu_lock_acquired = STANDARD_CPU_REQUEST_LOCK.acquire(blocking=False)
                if not standard_cpu_lock_acquired:
                    raise RuntimeError("Standard CPU analysis is already processing another request; wait for it to finish.")
                qwen_cpu = generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu"
                active_server = server if qwen_cpu else None
                fresh_qwen_pid = (active_server.process.pid if active_server and active_server.process else None)
                fresh_cpu_snapshot = (local_cpu_resource_snapshot(fresh_qwen_pid) if fresh_qwen_pid is not None
                                      else local_cpu_resource_snapshot())
                if qwen_cpu:
                    cpu_gate = evaluate_standard_cpu_request_resources(
                        fresh_cpu_snapshot,
                        server_process_rss_gib=fresh_cpu_snapshot.get("server_process_rss_gib"))
                else:
                    estimated_delta = (generation_status.get("resource_requirements") or {}).get(
                        "estimated_complete_operation_system_ram_delta_gb")
                    cpu_gate = evaluate_standard_cpu_model_resources(
                        fresh_cpu_snapshot, expected_operation_ram_gib=estimated_delta)
                if not cpu_gate["ready"]:
                    raise RuntimeError("Standard CPU request refused before inference: " + "; ".join(cpu_gate["blockers"]))
            # The toolbox already owns its generator lease; hand ownership to the
            # inference lifecycle so residency can unload it before a verifier.
            active_server_profile = st.session_state.get("tavci_ui_lease_profile")
            if not standard_cpu_mode:
                release_session_server_lease(st.session_state)
            result = UnderstandingPipeline(tb, ucfg).run(image)
            if phase29_use_da and not phase29_use_crn:
                result.tavci.setdefault("deep_learning", {
                    "mode": "da_cnn_only", "degradation_analysis": deep_learning_degradation,
                    "crn": "disabled; DA-CNN transformation recommendation only"})
            result_session_key = "vu_preview_result" if is_engineering_preview else "vu_result"
            st.session_state[result_session_key] = (key, result)
        except Exception as e:  # noqa: BLE001
            st.session_state.pop("vu_preview_result" if is_engineering_preview else "vu_result", None)
            st.error(f"Analysis failed: {type(e).__name__}: {e}")
        finally:
            if standard_cpu_mode:
                qwen_pid = (server.process.pid if generation_status.get("registry_key") == "gguf-qwen2.5-vl-3b-cpu"
                            and server and server.process and server.process.poll() is None else None)
                after_cpu = (local_cpu_resource_snapshot(qwen_pid) if qwen_pid is not None
                             else local_cpu_resource_snapshot())
                after_check = (evaluate_standard_cpu_request_resources(after_cpu,
                    server_process_rss_gib=after_cpu.get("server_process_rss_gib")) if qwen_pid else
                    evaluate_standard_cpu_resources(after_cpu))
                st.session_state["vu_standard_cpu_resource_telemetry"] = {
                    "before_request": fresh_cpu_snapshot if "fresh_cpu_snapshot" in locals() else None,
                    "after_request": after_cpu, "after_check": after_check,
                }
                if not after_check["ready"]:
                    logging.getLogger(__name__).warning(
                        "Standard CPU request completed/failed with post-request resource warning: %s",
                        after_check["blockers"])
            tb.release_all("analysis finished: release local weights after result serialization")
            if standard_cpu_lock_acquired:
                STANDARD_CPU_REQUEST_LOCK.release()
            if is_engineering_preview:
                st.session_state["vu_preview_authorization_consumed"] = True
saved = st.session_state.get("vu_preview_result" if is_engineering_preview else "vu_result")
if not saved:
    st.stop()
res = saved[1]
if is_engineering_preview:
    st.warning("ENGINEERING PREVIEW RESULT · non-research · not an approved research run or human annotation.")
if saved[0] != key:
    st.warning("This is a cached result from different image/settings or a different source fingerprint. It is not evidence for the current configuration; press Analyse to refresh.")
if res.simulated:
    st.warning("SIMULATED output (scripted test doubles). Not a model result.")
if res.abstained:
    st.warning("The system abstained from detailed claims: too little could be checked against independent evidence.")
_lvl = (res.verification or {}).get("level")
if _lvl in {"independent_vlm", "self_model", "cross_model"}:
    st.info("Verification: " + res.verification["statement"])
elif _lvl:
    st.warning("Verification level: " + _lvl.replace("_", " ") + ". " + res.verification["statement"])
for n in res.notes[:6]:
    st.caption("note: " + n)
_ow = (res.open_world or {}).get("unexplained_regions") or []
if _ow:
    st.caption(f"{len(_ow)} salient region(s) not covered by the description (class-agnostic, unlabelled): "
               + "; ".join((r["verifier_name"] + " (unconfirmed)") if r["verifier_name"] else "unidentified" for r in _ow))
if res.memory:
    st.caption(f"Measured during this analysis: peak VRAM {res.memory.get('peak_vram_allocated_gb')} GB; "
               f"peak process RAM {res.memory.get('peak_ram_process_gb_this_call')} GB; "
               f"minimum available system RAM {res.memory.get('minimum_available_system_ram_gb_this_call')} GB. "
               f"Resident models now: {', '.join(res.memory.get('resident', [])) or 'none'}.")

t_desc, t_insp, t_evid, t_enh, t_perf, t_exp = st.tabs(["Description", "Inspection", "Evidence ledger", "Enhancement lab", "Performance", "Export"])

with t_desc:
    reconstruction = res.caption_reconstruction
    if standard_cpu_mode and verification_strategy == "self" and reconstruction is None:
        st.info("Phase 26.1 reconstruction did not run for this result. Enable four-view TAVCI analysis and run Analyse to extract, batch-verify, and reconstruct claims.")
    if res.execution_provenance:
        st.caption(f"Analysis run `{res.execution_provenance.get('analysis_run_id', 'unknown')}` · extractor `{res.execution_provenance.get('extractor_id', 'unknown')}` · reconstruction `{res.execution_provenance.get('reconstruction_execution_status', 'not selected')}` · execution profile `{res.execution_provenance.get('development_execution_profile', 'not applicable')}`")
    if reconstruction is not None:
        original_outcome = res.candidates.get("original")
        selected_outcome = res.candidates.get(res.selected)
        st.subheader("Original caption")
        st.write(original_outcome.caption if original_outcome else "No original-image caption was returned.")
        st.subheader("Selected candidate caption")
        st.caption(f"Raw candidate `{res.selected}`; preserved unchanged.")
        st.write(selected_outcome.caption if selected_outcome else "No selected candidate caption was returned.")
        st.subheader("Evidence-guided revised caption")
        st.caption("Standard CPU development output based on the same model's original-image self-assessments. Not independent evidence or human-verified.")
        validation = reconstruction.get("validation") or {}
        if reconstruction.get("status") == "reconstructed" and reconstruction.get("text"):
            st.write(reconstruction["text"])
            raw_original = original_outcome.caption if original_outcome else ""
            if raw_original:
                from src.development_caption import caption_text_diff
                st.subheader("Text changes from the original caption")
                st.code(caption_text_diff(raw_original, reconstruction["text"]), language="diff")
            if validation.get("caption_change_status") == "no_supported_caption_change_identified":
                st.info("No supported caption change was identified. The draft and evidence-guided rendering are shown separately for comparison.")
            else:
                st.success("Supported content change produced by the evidence-guided plan; this is not a claim of measured factual-accuracy improvement.")
        elif reconstruction.get("status") in {"abstained_no_supported_facts", "no_supported_change"}:
            st.info(reconstruction.get("validation", {}).get(
                "reason", "No claim passed original-image evidence admission, so no revised caption is emitted. The original and selected raw captions remain available below; uncertainty is not treated as falsity."))
        elif reconstruction.get("status") == "disabled_for_verification_strategy":
            st.info(reconstruction.get("reason", "Reconstruction is disabled for this verification strategy."))
        else:
            st.warning("Caption reconstruction did not pass its content validation. The raw captions are preserved; no revised caption is presented as verified.")
        provenance = reconstruction.get("execution_provenance") or {}
        if provenance.get("extraction_execution_status") not in (None, "completed"):
            st.warning("Structured claim extraction did not complete: " + str(
                provenance.get("extraction_reason") or provenance.get("extraction_execution_status")))
        plan = reconstruction.get("content_plan") or {}
        labels = (("retained", "Supported detail retained"), ("added", "Supported detail added"),
                  ("removed_contradicted", "Contradicted detail removed"),
                  ("omitted_uncertain", "Uncertain detail omitted"), ("qualified", "Qualified detail"),
                  ("unresolved", "Conflicting assessments"), ("not_assessed", "Not assessed"))
        st.subheader("Caption changes and evidence ledger")
        change_rows = []
        for bucket, label in labels:
            for row in plan.get(bucket, []):
                change_rows.append({"decision": label, "claim_id": row.get("claim_id"),
                                    "claim": row.get("claim"), "candidate sources": ", ".join(
                                        source.get("candidate", "") for source in row.get("sources", [])),
                                    "source claim IDs": ", ".join(
                                        source.get("claim_id", "") for source in row.get("sources", [])),
                                    "reason": row.get("reason"),
                                    "evidence": "; ".join(sorted({e.get("family", "")
                                        for verdict in row.get("verdicts", [])
                                        for e in verdict.get("evidence", []) if e.get("family")}))})
        if change_rows:
            st.dataframe(pd.DataFrame(change_rows), hide_index=True, width="stretch")
        else:
            st.info("No claim-level changes were supported by the available assessments.")
        st.caption(f"Extractor: `{provenance.get('extractor_id', res.execution_provenance.get('extractor_id', 'unknown'))}` · reconstruction policy: `{reconstruction.get('policy_id')}` · extraction status: `{provenance.get('extraction_execution_status', 'not recorded')}` · validation: `{validation.get('status', 'not run')}` · realization: deterministic approved-claim plan (0 additional calls).")
    fmt = st.radio("Output format", FORMATS, horizontal=True, index=1)
    st.markdown(res.outputs.get(fmt, "(format not generated)").replace("\n", "  \n"))
    expanded = getattr(res, "model_assisted_expanded_output", {}) or {}
    with st.expander("Model-assisted expanded caption (not independently verified)", bool(expanded.get("claims"))):
        st.markdown(expanded.get("text", "No separate model-assisted output is available.").replace("\n", "  \n"))
        st.caption("This output does not change the conservative evidence-grounded description and is excluded from primary research metrics.")
    if res.writer_audit.get(fmt):
        a = res.writer_audit[fmt]
        st.caption(f"writer: {'used' if a['used_writer'] else 'not used'} ({a['reason']})")

with t_insp:
    st.subheader("Task and models")
    c1, c2 = st.columns(2)
    c1.json(res.route.to_dict())
    c2.dataframe(models_dataframe(res.models), hide_index=True, width="stretch")
    chosen = res.candidates.get(res.selected)
    boxes = claim_boxes(chosen.verdicts) if chosen else []
    st.subheader("Regions that support claims (real detector / probe boxes only)")
    if boxes:
        st.image(draw_boxes(image, boxes), width="stretch")
    else:
        st.info("No claim has a supporting region (no detector ran or nothing was localised).")
    st.subheader("Views inspected")
    st.dataframe(pd.DataFrame(res.views), hide_index=True, width="stretch")
    if res.supplemental_region_observations:
        st.subheader("Supplemental crop-caption hypotheses (not TAVCI inspections)")
        st.caption("These are generated by the caption model from original-image crops. They are kept separate from global candidates and are not independent evidence.")
        st.caption(f"Region-caption calls: {res.usage.get('supplemental_region_caption_calls', 0)}; mode view limit: {res.experiment_config.get('supplemental_region_caption_limit_by_mode', 0)}; TAVCI targeted calls: {res.usage.get('targeted_inspection_calls', 0)}.")
        for observation in res.supplemental_region_observations:
            with st.expander(f"{observation['view_id']} — {observation['source_type']}"):
                st.write(observation.get("generated_caption") or "No crop caption was returned.")
                st.write({"crop_coordinates": observation.get("crop_coordinates"),
                          "source_model": observation.get("source_model"),
                          "source_image_hash": observation.get("source_image_hash"),
                          "claim_counts": observation.get("claim_counts", {})})
                st.caption(observation.get("verification_note", "Crop captions are hypotheses, not independent verification."))
                if observation.get("claims"):
                    st.dataframe(pd.DataFrame([{"claim": row["claim"].get("text"),
                                                "status": row.get("verification_status"),
                                                "independent evidence": row.get("independent_evidence_available")}
                                               for row in observation["claims"]]), hide_index=True, width="stretch")
    if res.detections:
        st.subheader("Detections")
        st.dataframe(pd.DataFrame([d.to_dict() for d in res.detections]), hide_index=True, width="stretch")
    if res.ocr:
        st.subheader("OCR")
        st.code(res.ocr.text or "(no text)")
    if res.specialist:
        st.subheader(f"Specialist: {res.specialist.kind}")
        st.json(res.specialist.to_dict())

with t_evid:
    chosen = res.candidates.get(res.selected)
    if not chosen or not chosen.verdicts:
        st.info("No claims have independent evidence yet (verification may be disabled or no caption is available).")
    else:
        L = res.ledger
        a, b, c, d = st.columns(4)
        a.metric("Supported", L["counts"]["supported"])
        b.metric("Partial", L["counts"]["partial"])
        c.metric("Uncertain", L["counts"]["uncertain"])
        d.metric("Unsupported", L["counts"]["unsupported"])
        st.dataframe(claims_dataframe(chosen.verdicts), hide_index=True, width="stretch")
        pick = st.selectbox("Inspect evidence for claim", [f"{v.claim.id}: {v.claim.text}" for v in chosen.verdicts])
        v = next(x for x in chosen.verdicts if x.claim.id == pick.split(":")[0])
        st.caption(v.rationale)
        st.dataframe(evidence_dataframe(v), hide_index=True, width="stretch")
        st.caption("`counted = False`: evidence from the model that wrote the caption (or its family) is shown for transparency but never counts.")

with t_enh:
    selection = (res.tavci or {}).get("enhancement_selection", {})
    st.markdown(f"**Selected caption candidate:** `{res.selected}`. {res.selection_reason}")
    st.caption(f"Effective enhancement policy: `{selection.get('policy', 'not recorded')}`. Four-view TAVCI: "
               f"{'enabled' if (res.tavci or {}).get('enabled') else 'disabled'} and controlled independently.")
    axes = res.selection_axes or {}
    st.subheader("Evidence and caption-quality comparison")
    axis_cols = st.columns(3)
    axis_cols[0].markdown(f"**Evidence-preferred**  \n`{axes.get('evidence_preferred_candidate') or 'not established'}`")
    quality_preferred = axes.get("caption_quality_preferred_candidate")
    quality_status = axes.get("caption_quality_status", "not assessed")
    axis_cols[1].markdown(f"**Caption-quality**  \n`{quality_preferred or 'no unique preference'}`")
    axis_cols[1].caption(str(quality_status).replace("_", " ") + "; automated scores are uncalibrated diagnostics.")
    axis_cols[2].markdown(f"**Final selection**  \n`{axes.get('final_selected_candidate') or res.selected}`")
    if axes.get("human_preference_provenance_status") != "not_supplied":
        st.info("Human preference provenance: caller-supplied and unverified. The application has no evidence that this record was blinded, locked, or adjudicated.")
    if axes.get("human_preference_changed_selection"):
        st.caption("The eligible caller preference changed the final selection; see the separate evidence-selector rationale below.")
    if axes.get("evidence_selector_rationale"):
        st.caption(f"Evidence selector: {axes['evidence_selector_rationale']}")
    if axes.get("final_selection_rationale"):
        st.caption(f"Final selection: {axes['final_selection_rationale']}")
    if axes.get("caption_quality_comparison"):
        with st.expander("Caption-quality diagnostic details"):
            st.json(axes["caption_quality_comparison"])
    st.caption("Quality judgments and image-fact evidence are separate. Provisional text diagnostics cannot promote a caption past the evidence and retention gate. Human pairwise ratings are not inferred from model scores.")
    from src.image_enhancement import pil_to_rgb_array
    from src.image_quality import compute_quality
    original_quality = compute_quality(pil_to_rgb_array(image))
    rows = []
    for k, o in res.candidates.items():
        statuses = [v.status if v.verified else "unverified" for v in o.verdicts]
        q = compute_quality(pil_to_rgb_array(res.view_images[k])) if k in res.view_images else None
        q_delta = ({"brightness": round(q.mean_brightness-original_quality.mean_brightness, 2),
                    "contrast": round(q.contrast-original_quality.contrast, 2),
                    "sharpness": round(q.sharpness-original_quality.sharpness, 2),
                    "noise_sigma": round(q.noise_sigma-original_quality.noise_sigma, 2),
                    "clipped_fraction": round(q.clipped_fraction-original_quality.clipped_fraction, 4)} if q else {})
        rows.append({"candidate": k, "selected": k == res.selected, "caption": o.caption,
                     "supported": statuses.count("supported"), "partial": statuses.count("partial"),
                     "uncertain/unverified": statuses.count("uncertain") + statuses.count("unverified"),
                     "contradicted": statuses.count("unsupported"), "quality change (not semantic evidence)": q_delta,
                     "caption quality (uncalibrated)": o.caption_quality.get("dimension_scores_1_to_5", {}),
                     "quality diagnostic status": o.caption_quality.get("status"),
                     "selection components": o.score_components,
                     "enhancement-dependent details": "; ".join(o.enhancement_dependent)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Claim checks for every candidate use the untouched original image. Pixel-quality changes are not proof of semantic caption improvement. A candidate may add supported attributes, actions or relations as well as object categories; the existing retention and evidence-margin gates still apply.")
    for k, o in res.candidates.items():
        if k == "original":
            continue
        with st.expander(f"Candidate comparison: {k}{' (selected)' if k == res.selected else ''}"):
            col_original, col_candidate = st.columns(2)
            col_original.image(image, caption="Untouched original (verification authority)", width="stretch")
            if k in res.view_images:
                col_candidate.image(res.view_images[k], caption=f"Candidate view: {k}", width="stretch")
            st.markdown("**Candidate caption**")
            st.write(o.caption or "No caption returned.")
            st.json(o.score_components)
    if not selection.get("candidate_keys"):
        st.info("No enhancement candidates were eligible under the selected policy. Four-view TAVCI settings do not change this policy.")
    tavci_result = res.tavci or {}
    tr = tavci_result.get("transformations", {})
    deep_learning_result = tavci_result.get("deep_learning")
    if deep_learning_result:
        st.subheader("Phase 30 Experimental Learned Modules")
        mode_label = deep_learning_result.get("mode", "combined")
        if mode_label == "da_cnn_only":
            st.caption("DA-CNN recommendations selected optional views. No CRN ranking was run. Original-image verification remains the claim-admission gate.")
        elif deep_learning_result.get("crn_probability_calibrated", True):
            st.caption("The CRN score prioritizes claims only. Original-image verification remains the claim-admission gate.")
        else:
            st.caption("The CRN score is uncalibrated and is shown for software experimentation only. Original-image verification remains the claim-admission gate.")
        degradation = deep_learning_result.get("degradation_analysis") or {}
        if degradation:
            dl_cols = st.columns(3)
            dl_cols[0].metric("Predicted degradation", str(degradation.get("degradation_class", "unknown")).replace("_", " "))
            dl_cols[1].metric("Predicted severity", f"{float(degradation.get('degradation_severity', 0.0)):.3f}")
            dl_cols[2].metric("Recommended enhancements", ", ".join(degradation.get("recommended_enhancements", [])) or "None; keep original")
        if degradation:
            st.dataframe(pd.DataFrame([{"enhancement": name, "predicted benefit delta": score}
                                       for name, score in (degradation.get("predicted_enhancement_benefits") or {}).items()]),
                         hide_index=True, width="stretch")
            st.caption("Predicted benefit is an uncalibrated score delta from measured object-F1 and CLIP targets; it is not a probability.")
        st.json({k: v for k, v in deep_learning_result.items() if k != "degradation_analysis"})
        target_summary = tavci_result.get("targeted_inspections", [])
        if target_summary:
            st.dataframe(pd.DataFrame([{"rank": row.get("rank"), "claim": row.get("claim"),
                                        "CRN score": row.get("crn_error_probability"),
                                        "calibrated": row.get("crn_probability_calibrated", False),
                                        "stability": row.get("trajectory_state"),
                                        "inspection status": row.get("inspection_status"),
                                        "final verdict": (row.get("final_inspection_result") or {}).get("status")}
                                       for row in target_summary]), hide_index=True, width="stretch")
    phase28_features = tavci_result.get("preinspection_feature_collection") or {}
    if phase28_features:
        st.subheader("Phase 28 unlabeled CRN features")
        st.caption("These rows were collected before targeted inspection. They are feature records, not claim labels or independent evidence.")
        st.dataframe(pd.DataFrame([{"claim": row.get("claim_text"),
                                    "legacy priority": row.get("legacy_tavci_priority"),
                                    "schema": row.get("feature_schema")}
                                   for row in phase28_features.get("rows", [])]), hide_index=True, width="stretch")
        st.download_button("Download CRN feature rows (JSONL)",
                           "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
                                   for row in phase28_features.get("rows", [])),
                           "tavci_crn_unlabeled_features.jsonl", "application/x-ndjson")
    st.subheader("Enhancement transformation provenance")
    if tr:
        st.dataframe(pd.DataFrame([{"view": k, **v} for k, v in tr.items()]), hide_index=True, width="stretch")
        view_keys = list(res.view_images)
        if view_keys:
            cols = st.columns(min(3, len(view_keys)))
            for i, view_key in enumerate(view_keys):
                cols[i % len(cols)].image(res.view_images[view_key], caption="Original image" if view_key == "original" else f"Transformed view: {view_key}", width="stretch")
    else:
        st.info("No transformation provenance was recorded for this analysis.")
    if tavci_result.get("enabled"):
        preflight = tavci_result.get("target_inspection_preflight", {})
        if preflight:
            st.subheader("Target-inspection readiness")
            st.json(preflight)
            if not preflight.get("eligible_by_declared_capabilities"):
                st.warning("Target inspection is not configured as an eligible local structured VQA operation. A prioritized claim is not an inspection.")
        st.subheader("TAVCI claim changes across image views")
        st.caption(tavci_result.get("generator_dependency", "Transformation captions are not independent votes."))
        trajectories = tavci_result.get("claim_groups", [])
        if trajectories:
            st.markdown("**Claim trajectories (group state is separate from each verdict)**")
            st.dataframe(pd.DataFrame(trajectories), hide_index=True, width="stretch")
        claim_rows = tavci_result.get("claims", [])
    else:
        claim_rows = []
    if tavci_result.get("enabled") and claim_rows:
        st.markdown("**Individual claim occurrences and original-image evidence**")
        claim_view = [{"view": x.get("view"), "claim": x.get("claim"), "kind": x.get("kind"),
                       "subject": x.get("subject"), "property": x.get("property"), "value": x.get("value"),
                       "semantic group": x.get("semantic_group_id"), "individual verdict": x.get("individual_verdict"),
                       "independent evidence present": x.get("verified"), "targeted": x.get("targeted_inspection"),
                       "final disposition": x.get("final_disposition"), "provenance": x.get("transformation_id")}
                      for x in claim_rows]
        st.dataframe(pd.DataFrame(claim_view), hide_index=True, width="stretch")
        with st.expander("Claim evidence and rationale"):
            for x in claim_rows:
                st.markdown(f"**{x.get('view')}: {x.get('claim')}** — {x.get('individual_verdict')}")
                if x.get("verification"):
                    st.write(x["verification"].get("rationale", "No rationale recorded."))
                    st.json(x["verification"].get("evidence", []))
        target_rows = tavci_result.get("targeted_inspections", [])
        accounting = tavci_result.get("inspection_accounting", {})
        if accounting:
            st.markdown("**TAVCI inspection accounting**")
            st.json(accounting)
        if target_rows:
            st.markdown("**Targeted original-image inspections**")
            st.dataframe(pd.DataFrame([{k: v for k, v in row.items() if k != "verdict"} for row in target_rows]), hide_index=True, width="stretch")
            st.markdown("**Separate model verification predictions**")
            st.caption("These predictions are not human annotations or ground truth. They do not affect E/F/G claim selection.")
            model_rows = []
            for row in target_rows:
                operation = row.get("inspection_operation") or {}
                prediction = operation.get("verification_result") or {}
                if prediction:
                    model_rows.append({"claim_id": prediction.get("claim_id"),
                        "claim": row.get("claim_text") or row.get("claim"),
                        "strategy": prediction.get("strategy"),
                        "verifier_model_id": prediction.get("verifier_model_id"),
                        "revision": prediction.get("verifier_revision"),
                        "verdict": prediction.get("verdict"), "confidence (uncalibrated)": prediction.get("confidence"),
                        "visible evidence": prediction.get("visible_evidence"),
                        "explanation": prediction.get("explanation"),
                        "execution status": prediction.get("execution_status"),
                        "human annotation": prediction.get("human_annotation")})
            if model_rows:
                st.dataframe(pd.DataFrame(model_rows), hide_index=True, width="stretch")
            with st.expander("Targeted inspection evidence"):
                for row in target_rows:
                    st.markdown(f"**{row.get('claim')}** — {', '.join(row.get('selection_reasons', [])) or 'selected by heuristic priority'}")
                    if row.get("verdict"):
                        st.write(row["verdict"].get("rationale", ""))
                        st.json(row["verdict"].get("evidence", []))
        st.markdown("**Claims retained in the evidence-grounded description**")
        st.write("; ".join(tavci_result.get("final_supported_claims", [])) or "No selected-view claim passed original-image verification.")
        with st.expander("Claim outcomes by evidence status"):
            st.write("Partially supported (use less specific wording)")
            st.write("; ".join(tavci_result.get("final_partial_claims", [])) or "None")
            st.write("Uncertain or unverified (abstain)")
            st.write("; ".join(tavci_result.get("final_uncertain_claims", [])) or "None")
            st.write("Contradicted by available evidence")
            st.write("; ".join(tavci_result.get("final_unsupported_claims", [])) or "None")
            st.write("Important details still unverified")
            st.write("; ".join(tavci_result.get("omitted_or_unverified_details", [])) or "None recorded")
        with st.expander("Effective experiment configuration and resource use"):
            st.json(tavci_result.get("experiment_config", {}))
            st.json(res.usage)
    else:
        st.info("Four-view TAVCI is disabled or no cross-view claims were produced. Enhancement candidate selection remains independently controlled by the enhancement policy above.")
    if tavci_result.get("enabled"):
        st.caption("Transformation agreement is correlated evidence from one generator, not independent votes. Support values are not calibrated probabilities.")

with t_perf:
    u = res.usage
    a, b, c = st.columns(3)
    a.metric("Model calls", u["model_calls"])
    b.metric("Total latency (s)", round(u["total_latency_ms"] / 1000, 2))
    c.metric("Cost (USD)", "unknown" if u["total_cost_usd"] is None else round(u["total_cost_usd"], 4))
    if u["cost_note"]:
        st.caption(u["cost_note"])
    st.markdown("**Calls by stage**")
    st.dataframe(pd.DataFrame([{"stage": k, "calls": v} for k, v in u["calls_by_stage"].items()]), hide_index=True)
    st.markdown("**By model**")
    st.dataframe(pd.DataFrame([{"model": k, **v} for k, v in u["by_model"].items()]), hide_index=True)
    st.markdown("**Stage timings (ms)**")
    st.dataframe(pd.DataFrame([{"stage": k, "ms": v} for k, v in res.timings_ms.items()]), hide_index=True)

with t_exp:
    st.download_button("Download full analysis (JSON)", result_json(res), "understanding.json", "application/json")
    st.download_button("Download claims (CSV)", claims_csv(res), "claims.csv", "text/csv")
    export_rows = (((res.tavci or {}).get("preinspection_feature_collection") or {}).get("rows") or [])
    if export_rows:
        st.download_button("Download pre-inspection CRN features (JSONL)",
                           "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in export_rows),
                           "tavci_crn_unlabeled_features.jsonl", "application/x-ndjson")
