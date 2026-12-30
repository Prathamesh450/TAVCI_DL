"""Safe lifecycle-state derivation for the local llama.cpp UI controls."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import math
import ntpath
import os
from typing import Any, Mapping, Sequence


class ServerLifecycleState(str, Enum):
    STOPPED = "STOPPED"
    STARTING = "STARTING"
    RUNNING_APPROVED = "RUNNING_APPROVED"
    RUNNING_UNATTESTED = "RUNNING_UNATTESTED"
    RUNNING_EXTERNAL = "RUNNING_EXTERNAL"
    STOPPING = "STOPPING"
    START_FAILED = "START_FAILED"
    IDENTITY_UNKNOWN = "IDENTITY_UNKNOWN"


@dataclass(frozen=True)
class ServerLifecycle:
    state: ServerLifecycleState
    ownership: str
    process_running: bool
    listener_running: bool
    identity_verified: bool
    start_enabled: bool
    stop_enabled: bool
    start_reason: str
    stop_reason: str
    next_action: str

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["state"] = self.state.value
        return result


def _valid_identity(identity: Mapping[str, Any] | None) -> bool:
    if not identity:
        return False
    try:
        pid = int(identity.get("pid"))
        create_time = float(identity.get("process_create_time_epoch"))
    except (TypeError, ValueError, OverflowError):
        return False
    path = identity.get("executable_path")
    return pid > 0 and bool(path) and math.isfinite(create_time) and create_time > 0


def _normalized_path(value: Any) -> str:
    if not value:
        return ""
    path = str(value)
    if "\\" in path or (len(path) > 1 and path[1] == ":"):
        return ntpath.normcase(ntpath.normpath(path))
    return os.path.normcase(os.path.realpath(path))


def identities_match(process_identity: Mapping[str, Any] | None,
                     listener_identity: Mapping[str, Any] | None,
                     *, create_time_tolerance_seconds: float = 0.05) -> bool:
    """Require PID, executable path and process creation time to agree."""
    if not _valid_identity(process_identity) or not _valid_identity(listener_identity):
        return False
    assert process_identity is not None and listener_identity is not None
    try:
        return (
            int(process_identity["pid"]) == int(listener_identity["pid"])
            and _normalized_path(process_identity["executable_path"])
            == _normalized_path(listener_identity["executable_path"])
            and math.isclose(float(process_identity["process_create_time_epoch"]),
                             float(listener_identity["process_create_time_epoch"]),
                             rel_tol=0.0, abs_tol=create_time_tolerance_seconds)
        )
    except (KeyError, TypeError, ValueError, OverflowError):
        return False


def derive_server_lifecycle(*, process_running: bool,
                            process_identity: Mapping[str, Any] | None,
                            listener: Mapping[str, Any] | None,
                            current_session_owns_server: bool,
                            runtime_attested: bool,
                            start_preflight_reasons: Sequence[str] = (),
                            action_state: str | None = None) -> ServerLifecycle:
    """Resolve lifecycle and safe actions without controlling any process."""
    listener = listener or {}
    listening = bool(listener.get("listening"))
    listener_query_available = listener.get("inspection_status", "available") == "available"
    listener_ambiguous = bool(listener.get("identity_ambiguous"))
    owned_identity_valid = bool(process_running and _valid_identity(process_identity))
    listener_identity_valid = bool(listening and not listener_ambiguous and _valid_identity(listener))
    identity_verified = bool(owned_identity_valid and not listener_ambiguous and (
        not listening or identities_match(process_identity, listener)
    ))
    reasons = tuple(str(reason).strip() for reason in start_preflight_reasons if str(reason).strip())

    if action_state == "starting":
        state = ServerLifecycleState.STARTING
        ownership = "current_session" if current_session_owns_server else "unknown"
    elif action_state == "stopping":
        state = ServerLifecycleState.STOPPING
        ownership = "current_session" if current_session_owns_server else "unknown"
    elif process_running:
        if current_session_owns_server and identity_verified:
            state = (ServerLifecycleState.RUNNING_APPROVED if runtime_attested
                     else ServerLifecycleState.RUNNING_UNATTESTED)
            ownership = "current_session"
        elif current_session_owns_server:
            state = ServerLifecycleState.IDENTITY_UNKNOWN
            ownership = "unknown"
        elif listener_identity_valid or owned_identity_valid:
            state = ServerLifecycleState.RUNNING_EXTERNAL
            ownership = "outside_current_session"
        else:
            state = ServerLifecycleState.IDENTITY_UNKNOWN
            ownership = "unknown"
    elif listening:
        if listener_identity_valid:
            state = ServerLifecycleState.RUNNING_EXTERNAL
            ownership = "external"
        else:
            state = ServerLifecycleState.IDENTITY_UNKNOWN
            ownership = "unknown"
    elif not listener_query_available:
        state = ServerLifecycleState.IDENTITY_UNKNOWN
        ownership = "unknown"
    elif action_state == "start_failed":
        state = ServerLifecycleState.START_FAILED
        ownership = "none"
    else:
        state = ServerLifecycleState.STOPPED
        ownership = "none"

    start_enabled = state in {ServerLifecycleState.STOPPED, ServerLifecycleState.START_FAILED} and not reasons
    stop_enabled = (state in {ServerLifecycleState.RUNNING_APPROVED, ServerLifecycleState.RUNNING_UNATTESTED}
                    and current_session_owns_server and identity_verified)

    port = listener.get("port", 8091)
    if listening:
        start_reason = f"Cannot start another local GGUF server while port {port} is occupied by an existing server."
    elif process_running:
        start_reason = "A project server process is already active; verify its listener identity before another start."
    elif not listener_query_available:
        start_reason = f"Port {port} ownership could not be inspected; startup is disabled until listener identity is available."
    elif reasons:
        start_reason = "Start is blocked by preflight: " + "; ".join(reasons)
    elif state == ServerLifecycleState.START_FAILED:
        start_reason = "The last startup failed. Review the local log, then retry after correcting the reported issue."
    else:
        start_reason = "Preflight passed; starting this configured local server is available."

    if stop_enabled:
        stop_reason = "This session owns the verified server process and may release its server lease."
    elif state == ServerLifecycleState.RUNNING_EXTERNAL:
        stop_reason = ("This server is running outside the current application session. Stop it through its original launcher "
                       "before starting a replacement.")
    elif state == ServerLifecycleState.IDENTITY_UNKNOWN:
        stop_reason = "Stop is disabled because the listener or process identity is incomplete or does not match. No PID will be terminated."
    elif process_running and not current_session_owns_server:
        stop_reason = "This process is not owned by the current application session; its lease cannot be released here."
    elif state == ServerLifecycleState.STARTING:
        stop_reason = "The server is starting; Stop remains disabled until the launch identity is verified."
    elif state == ServerLifecycleState.STOPPING:
        stop_reason = "The server is already stopping."
    else:
        stop_reason = "No verified server process is owned by this application session."

    if state == ServerLifecycleState.RUNNING_EXTERNAL:
        next_action = stop_reason
    elif state == ServerLifecycleState.RUNNING_UNATTESTED:
        next_action = ("The current session may stop this exact process. Replace it only with the approved runtime, then pass "
                       "schema-3 CUDA and projector placement validation before analysis.")
    elif state == ServerLifecycleState.RUNNING_APPROVED:
        next_action = "Runtime attestation passed; analysis still requires current resource, verifier and toolbox preflight."
    elif state == ServerLifecycleState.IDENTITY_UNKNOWN:
        next_action = "Refresh status and confirm a unique loopback listener PID, executable path and process creation time."
    elif state == ServerLifecycleState.STOPPED:
        next_action = "Start is available only after file, resource and port preflight pass."
    elif state == ServerLifecycleState.START_FAILED:
        next_action = start_reason
    else:
        next_action = start_reason

    return ServerLifecycle(state, ownership, bool(process_running), listening, identity_verified,
                           start_enabled, stop_enabled, start_reason, stop_reason, next_action)
