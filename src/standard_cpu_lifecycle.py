"""Owned Standard CPU Qwen lifecycle handoff for sequential cross-model verification."""
from __future__ import annotations

import time
from typing import Any, Mapping


def release_owned_qwen_for_verifier(toolbox: Any, session: Mapping[str, Any], server: Any,
                                     profile_key: str, *, timeout_seconds: float = 12.0) -> dict[str, Any]:
    """Release only this session's exact port-8094 Qwen process before verifier load.

    Refuses ambiguous ownership, endpoint identity, or other live leases. It never
    adopts or stops an unrelated listener and does not start/restart a server.
    """
    from .llama_cpp_backend import (_listener_process_info, release_session_server_lease,
                                   session_owns_server_lease, local_cpu_resource_snapshot)
    from .standard_cpu_policy import evaluate_standard_cpu_resources

    if profile_key != "gguf-qwen2.5-vl-3b-cpu":
        raise RuntimeError("sequential Qwen release requires the exact Standard CPU profile")
    model_server = getattr(toolbox.generator, "server", None)
    if model_server is not server:
        raise RuntimeError("generation adapter does not reference the selected application server")
    if not session_owns_server_lease(session, server, profile_key):
        raise RuntimeError("current session does not own the Standard CPU Qwen server lease")
    process = getattr(server, "process", None)
    identity = dict(getattr(server, "process_identity", None) or {})
    if process is None or process.poll() is not None or identity.get("pid") != process.pid:
        raise RuntimeError("owned Standard CPU Qwen process is not live or its identity is incomplete")
    listener = _listener_process_info(server.port)
    if (listener.get("listening") is not True or listener.get("pid") != process.pid
            or listener.get("process_create_time_epoch") != identity.get("process_create_time_epoch")
            or str(listener.get("executable_path", "")).casefold() != str(server.executable.resolve()).casefold()
            or server._cpu_commandline_valid(listener.get("cmdline")) is not True):
        raise RuntimeError("Standard CPU Qwen listener ownership does not match the exact live process")
    endpoint = server.cpu_endpoint_readiness(listener)
    if endpoint.get("ready") is not True or endpoint.get("alias") != server.alias:
        raise RuntimeError("owned Standard CPU Qwen endpoint is not healthy with its configured alias")
    with server._lock:
        if server._leases != 2:
            raise RuntimeError("cannot release Qwen: expected exactly the current UI and generator leases")
    before = local_cpu_resource_snapshot(process.pid)
    gate = evaluate_standard_cpu_resources(before)
    if not gate.get("ready"):
        raise RuntimeError("Standard CPU OS pressure gate refused sequential release: " + "; ".join(gate.get("blockers", [])))

    model_id = getattr(toolbox.generator, "model_id", None)
    released_model = toolbox.release_managed_model(toolbox.generator, "sequential cross-model verification")
    if not released_model:
        raise RuntimeError("Qwen generation model lease release was not confirmed")
    with server._lock:
        if server._leases != 1:
            raise RuntimeError("Qwen server lease count changed unexpectedly during generator release")
    if not release_session_server_lease(session):
        raise RuntimeError("current UI server lease could not be released; verifier loading refused")

    deadline = time.monotonic() + max(0.1, float(timeout_seconds))
    listener_after = {}
    while time.monotonic() < deadline:
        listener_after = _listener_process_info(server.port)
        if process.poll() is not None and not listener_after.get("listening"):
            break
        time.sleep(0.1)
    stopped = process.poll() is not None
    listener_released = not listener_after.get("listening")
    if not (stopped and listener_released):
        raise RuntimeError("Qwen process and loopback listener were not both released before verifier loading")
    after = local_cpu_resource_snapshot()
    after_gate = evaluate_standard_cpu_resources(after)
    if not after_gate.get("ready"):
        raise RuntimeError("post-release Standard CPU OS pressure gate refused verifier loading: "
                           + "; ".join(after_gate.get("blockers", [])))
    return {"ready": True, "strategy": "cross_model", "release_method": "owned_qwen_process_and_listener",
            "generator_model_id": model_id, "server_pid": process.pid,
            "process_create_time_epoch": identity.get("process_create_time_epoch"),
            "profile_key": profile_key, "host": "127.0.0.1", "port": int(server.port),
            "model_lease_released": True, "ui_lease_released": True,
            "process_exit_confirmed": stopped, "listener_release_confirmed": listener_released,
            "pre_release_resources": before, "post_release_resources": after,
            "post_release_pressure_ready": bool(after_gate.get("ready")),
            "windows_ram_reserve_gib_informational": 3.0,
            "model_ram_estimates_admission_gates": False}


def release_local_generator_for_verifier(toolbox: Any) -> dict[str, Any]:
    """Unload a Standard CPU Transformers generator after its generation/selection stages."""
    from .llama_cpp_backend import local_cpu_resource_snapshot
    from .standard_cpu_policy import evaluate_standard_cpu_resources
    model = toolbox.generator
    model_id = getattr(model, "model_id", None)
    released = toolbox.release_managed_model(model, "sequential cross-model verification")
    if not released:
        raise RuntimeError("Standard CPU generator release could not be confirmed")
    if toolbox.residency is not None and toolbox.model_key(model) in toolbox.residency.resident_names():
        raise RuntimeError("generator remains in the residency manager; verifier loading refused")
    if hasattr(model, "_model") and getattr(model, "_model") is not None:
        raise RuntimeError("local generator weight object remains resident; verifier loading refused")
    if hasattr(model, "_processor") and getattr(model, "_processor") is not None:
        raise RuntimeError("local generator image processor remains resident; verifier loading refused")
    snapshot = local_cpu_resource_snapshot()
    gate = evaluate_standard_cpu_resources(snapshot)
    if not gate.get("ready"):
        raise RuntimeError("post-release Standard CPU OS pressure gate refused verifier loading: "
                           + "; ".join(gate.get("blockers", [])))
    return {"ready": True, "strategy": "cross_model", "release_method": "local_model_unload",
            "generator_model_id": model_id, "model_release_confirmed": True,
            "post_release_resources": snapshot, "post_release_pressure_ready": True,
            "windows_ram_reserve_gib_informational": 3.0,
            "model_ram_estimates_admission_gates": False}
