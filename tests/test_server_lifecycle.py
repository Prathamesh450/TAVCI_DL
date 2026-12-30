from src.server_lifecycle import ServerLifecycleState, derive_server_lifecycle, identities_match


def identity(pid=9712, path=r"C:\AI\llama-server.exe", created=1760000000.25):
    return {"pid": pid, "executable_path": path, "process_create_time_epoch": created}


def listener(info=None):
    return {"listening": False, "inspection_status": "available", **(info or {})}


def test_stopped_server_allows_start_only_after_preflight():
    view = derive_server_lifecycle(process_running=False, process_identity=None,
                                   listener=listener(), current_session_owns_server=False,
                                   runtime_attested=False)
    assert view.state is ServerLifecycleState.STOPPED
    assert view.start_enabled and not view.stop_enabled
    blocked = derive_server_lifecycle(process_running=False, process_identity=None,
                                     listener=listener(), current_session_owns_server=False,
                                     runtime_attested=False,
                                     start_preflight_reasons=["RAM below floor"])
    assert not blocked.start_enabled
    assert "RAM below floor" in blocked.start_reason


def test_external_listener_blocks_duplicate_start_and_stop():
    external = identity()
    view = derive_server_lifecycle(process_running=False, process_identity=None,
                                   listener=listener({**external, "listening": True}),
                                   current_session_owns_server=False, runtime_attested=False)
    assert view.state is ServerLifecycleState.RUNNING_EXTERNAL
    assert not view.start_enabled and not view.stop_enabled
    assert view.start_reason == "Cannot start another local GGUF server while port 8091 is occupied by an existing server."
    assert "outside the current application session" in view.stop_reason
    assert "original launcher" in view.stop_reason


def test_verified_session_owned_attested_process_can_be_stopped():
    process = identity()
    view = derive_server_lifecycle(process_running=True, process_identity=process,
                                   listener=listener({**process, "listening": True}),
                                   current_session_owns_server=True, runtime_attested=True)
    assert view.state is ServerLifecycleState.RUNNING_APPROVED
    assert not view.start_enabled and view.stop_enabled and view.identity_verified


def test_verified_owned_legacy_or_unattested_process_can_be_stopped_but_not_analyzed():
    process = identity()
    view = derive_server_lifecycle(process_running=True, process_identity=process,
                                   listener=listener({**process, "listening": True}),
                                   current_session_owns_server=True, runtime_attested=False)
    assert view.state is ServerLifecycleState.RUNNING_UNATTESTED
    assert not view.start_enabled and view.stop_enabled
    assert "schema-3 CUDA" in view.next_action


def test_other_session_process_is_not_current_session_stop_authority():
    process = identity()
    view = derive_server_lifecycle(process_running=True, process_identity=process,
                                   listener=listener({**process, "listening": True}),
                                   current_session_owns_server=False, runtime_attested=False)
    assert view.state is ServerLifecycleState.RUNNING_EXTERNAL
    assert not view.stop_enabled


def test_unknown_or_conflicting_listener_identity_disables_both_controls():
    process = identity()
    incomplete = derive_server_lifecycle(process_running=False, process_identity=None,
                                         listener=listener({"listening": True, "pid": 9712}),
                                         current_session_owns_server=False, runtime_attested=False)
    assert incomplete.state is ServerLifecycleState.IDENTITY_UNKNOWN
    assert not incomplete.start_enabled and not incomplete.stop_enabled
    conflict = derive_server_lifecycle(process_running=True, process_identity=process,
                                       listener=listener({**identity(pid=8811), "listening": True}),
                                       current_session_owns_server=True, runtime_attested=True)
    assert conflict.state is ServerLifecycleState.IDENTITY_UNKNOWN
    assert not conflict.stop_enabled
    ambiguous = derive_server_lifecycle(process_running=False, process_identity=None,
                                       listener=listener({"listening": True, "identity_ambiguous": True}),
                                       current_session_owns_server=False, runtime_attested=False)
    assert ambiguous.state is ServerLifecycleState.IDENTITY_UNKNOWN
    assert not ambiguous.start_enabled and not ambiguous.stop_enabled


def test_unavailable_listener_inspection_is_not_treated_as_free_port():
    view = derive_server_lifecycle(process_running=False, process_identity=None,
                                   listener={"listening": False, "inspection_status": "unavailable"},
                                   current_session_owns_server=False, runtime_attested=False)
    assert view.state is ServerLifecycleState.IDENTITY_UNKNOWN
    assert not view.start_enabled and not view.stop_enabled


def test_failed_start_is_visible_and_retry_requires_preflight():
    view = derive_server_lifecycle(process_running=False, process_identity=None,
                                   listener=listener(), current_session_owns_server=False,
                                   runtime_attested=False, action_state="start_failed")
    assert view.state is ServerLifecycleState.START_FAILED
    assert view.start_enabled and not view.stop_enabled
    blocked = derive_server_lifecycle(process_running=False, process_identity=None,
                                     listener=listener(), current_session_owns_server=False,
                                     runtime_attested=False, action_state="start_failed",
                                     start_preflight_reasons=["projector identity not verified"])
    assert not blocked.start_enabled


def test_identity_comparison_binds_pid_executable_and_process_creation_time():
    expected = identity()
    assert identities_match(expected, identity(path=r"c:\ai\LLAMA-SERVER.EXE", created=1760000000.26))
    assert not identities_match(expected, identity(pid=9911))
    assert not identities_match(expected, identity(path=r"C:\Other\llama-server.exe"))
    assert not identities_match(expected, identity(created=1760000010.0))

