from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

import pytest


def _powershell() -> str:
    if os.name != "nt":
        pytest.skip("Windows PowerShell integration is Windows-only; mocked logic tests remain portable")
    executable = shutil.which("powershell.exe") or shutil.which("powershell") or shutil.which("pwsh")
    if not executable:
        pytest.skip("PowerShell is not installed")
    return executable


def _run_ps(executable: str, script: str, *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run([executable, "-NoProfile", "-ExecutionPolicy", "Bypass", "-NonInteractive", "-Command", script],
                          text=True, capture_output=True, timeout=timeout, check=False)


def _make_isolated_project(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path]:
    project = tmp_path / "TAVCI project path with spaces"
    scripts = project / "scripts"
    configs = project / "configs"
    models = project / "models with spaces"
    scripts.mkdir(parents=True)
    configs.mkdir()
    models.mkdir()
    repository = Path(__file__).resolve().parents[1]
    shutil.copy2(repository / "scripts" / "start_qwen3b_gguf.ps1", scripts / "start_qwen3b_gguf.ps1")
    isolated_helper = scripts / "tavci_llama_runtime_helpers.ps1"
    shutil.copy2(repository / "scripts" / "tavci_llama_runtime_helpers.ps1", isolated_helper)
    with isolated_helper.open("a", encoding="utf-8") as handle:
        handle.write("\nfunction Get-TavciAvailableRamGiB { throw 'PLAN_ONLY_QUERIED_RAM' }\n")
        handle.write("function Assert-TavciVramFloor { throw 'PLAN_ONLY_QUERIED_VRAM' }\n")
        handle.write("function Get-TavciLoopbackListenerSnapshot { throw 'PLAN_ONLY_INSPECTED_PORT' }\n")
    model_path = models / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    projector_path = models / "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf"
    model_path.write_bytes(b"GGUF" + b"model fixture")
    projector_path.write_bytes(b"GGUF" + b"projector fixture")
    return project, configs, models, model_path, projector_path


def _write_valid_config(config_path: Path, models: Path) -> None:
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps({
        "gguf_dir": os.path.relpath(models, config_path.parents[1]),
        "port": 8091,
        "context_size": 2048,
        "gpu_layers": 99,
        "mmproj_offload": True,
        "parallel": 1,
        "minimum_free_vram_gib": 2.0,
    }), encoding="utf-8")


def _write_stub(path: Path, marker_name: str) -> Path:
    marker = path.parent / marker_name
    path.write_text(f'@echo off\r\necho invoked> "%~dp0{marker_name}"\r\nexit /b 0\r\n', encoding="ascii")
    return marker


def _invoke_plan(project: Path, config_argument: str, server_stub: Path, telemetry_stub: Path,
                 *, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    for key in ("EAIC_LLAMA_SERVER", "EAIC_GGUF_DIR", "EAIC_NVIDIA_SMI"):
        env.pop(key, None)
    env["EAIC_LLAMA_SERVER"] = str(server_stub)
    env["EAIC_NVIDIA_SMI"] = str(telemetry_stub)
    if extra_env:
        env.update(extra_env)
    launcher = project / "scripts" / "start_qwen3b_gguf.ps1"
    # Passing each value as its own CreateProcess argument exercises the safe
    # -File parameter boundary without constructing a nested shell string.
    return subprocess.run([
        _powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(launcher), "-ConfigPath", config_argument, "-PlanOnly",
    ], cwd=project, env=env, text=True, capture_output=True, timeout=30, check=False)


@pytest.mark.parametrize("relative_config", ["configs/plan config.json", "configs/plan.json"],
                         ids=["relative-config-with-spaces", "relative-config-no-spaces"])
def test_executable_plan_only_is_nonlaunching_and_independent_of_resource_or_port_state(tmp_path, relative_config):
    project, configs, models, _, _ = _make_isolated_project(tmp_path)
    config_path = project / relative_config
    _write_valid_config(config_path, models)
    server_marker = _write_stub(project / "llama-server harmless stub.cmd", "server-invoked.marker")
    telemetry_marker = _write_stub(project / "nvidia-smi harmless stub.cmd", "telemetry-invoked.marker")
    before_files = {str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()}

    result = _invoke_plan(project, relative_config.replace("/", "\\"),
                          project / "llama-server harmless stub.cmd",
                          project / "nvidia-smi harmless stub.cmd")
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert "TAVCI Qwen2.5-VL-3B launch plan" in output
    assert "Executable:" in output and "llama-server harmless stub.cmd" in output
    assert "Model:" in output and "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf" in output
    assert "Projector:" in output and "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf" in output
    assert '"--host" "127.0.0.1"' in output
    assert '"--port" "8091"' in output
    assert '"--n-gpu-layers" "99"' in output
    assert '"--mmproj-offload"' in output
    assert "RAM/VRAM" in output and "does not query" in output
    assert "Command:" in output
    assert "no server, helper executable, telemetry command, endpoint, or socket was invoked" in output
    assert not server_marker.exists()
    assert not telemetry_marker.exists()
    assert not (project / "results").exists()
    after_files = {str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()}
    assert after_files == before_files


@pytest.mark.parametrize("failure", ["missing-config", "invalid-config", "missing-model", "invalid-header", "missing-executable"],
                         ids=["missing-config", "malformed-json", "missing-gguf", "bad-gguf-header", "invalid-server-path"])
def test_plan_only_failure_paths_report_blockers_without_process_or_file_side_effects(tmp_path, failure):
    project, configs, models, model_path, projector_path = _make_isolated_project(tmp_path)
    config_path = configs / "safe config.json"
    _write_valid_config(config_path, models)
    if failure == "invalid-config":
        config_path.write_text('{ not-json', encoding="utf-8")
    elif failure == "missing-model":
        model_path.unlink()
    elif failure == "invalid-header":
        projector_path.write_bytes(b"NOPE invalid fixture")
    server_stub = project / "llama-server harmless stub.cmd"
    server_marker = _write_stub(server_stub, "server-invoked.marker")
    telemetry_stub = project / "nvidia-smi harmless stub.cmd"
    telemetry_marker = _write_stub(telemetry_stub, "telemetry-invoked.marker")
    if failure == "missing-config":
        config_argument = "configs\\absent config.json"
    else:
        config_argument = "configs\\safe config.json"
    server_value = str(server_stub)
    if failure == "missing-executable":
        server_value = str(project / "missing folder" / "llama server.exe")
    before = {str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()}
    result = _invoke_plan(project, config_argument, server_stub, telemetry_stub,
                          extra_env={"EAIC_LLAMA_SERVER": server_value})
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "Plan blocker:" in output
    assert "Plan-only mode; plan is blocked" in output
    assert not server_marker.exists() and not telemetry_marker.exists()
    assert not (project / "results").exists()
    after = {str(p.relative_to(project)) for p in project.rglob("*") if p.is_file()}
    assert after == before


def test_plan_only_with_missing_environment_variables_still_returns_a_blocked_safe_plan(tmp_path):
    project, configs, models, _, _ = _make_isolated_project(tmp_path)
    config = configs / "valid.json"
    _write_valid_config(config, models)
    env = os.environ.copy()
    for key in ("EAIC_LLAMA_SERVER", "EAIC_GGUF_DIR", "EAIC_NVIDIA_SMI"):
        env.pop(key, None)
    env["PATH"] = os.environ.get("SystemRoot", r"C:\Windows") + r"\System32"
    result = subprocess.run([
        _powershell(), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
        str(project / "scripts" / "start_qwen3b_gguf.ps1"), "-ConfigPath", "configs\\valid.json", "-PlanOnly",
    ], cwd=project, env=env, text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 2
    assert "not found without executing it" in (result.stdout + result.stderr)
    assert not (project / "results").exists()


def test_port_decisions_cover_free_occupied_unknown_races_and_creation_identity():
    helper = Path(__file__).resolve().parents[1] / "scripts" / "tavci_llama_runtime_helpers.ps1"
    helper_literal = str(helper).replace("'", "''")
    script = f"""
. '{helper_literal}'
function Row([string]$Address, $OwnerPid, $Created, [int]$Port = 8091) {{
  return [pscustomobject]@{{ local_address=$Address; local_port=$Port; pid=$OwnerPid; process_create_time_epoch=$Created; executable_path=''; command_line='' }}
}}
function Snapshot([string]$State, [object[]]$Rows, [int]$Port = 8091) {{
  return [pscustomobject]@{{ query_status=$State; port=$Port; listeners=@($Rows); reason='fixture reason' }}
}}
$cases = @(
  @{{ name='free'; snap=(Snapshot 'available' @()); want='free' }},
  @{{ name='expected-qwen-external'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9712 1700000000))); want='occupied' }},
  @{{ name='unrelated-process'; snap=(Snapshot 'available' @((Row '127.0.0.1' 4321 1700000000))); want='occupied' }},
  @{{ name='unknown-pid'; snap=(Snapshot 'available' @((Row '127.0.0.1' $null $null))); want='occupied_unknown_owner' }},
  @{{ name='unknown-query'; snap=(Snapshot 'unknown' @()); want='unknown' }},
  @{{ name='disappeared-between-checks'; snap=(Snapshot 'available' @()); expected=9001; created=1700000000.0; want='free' }},
  @{{ name='race-new-owner'; snap=(Snapshot 'available' @((Row '127.0.0.1' 5555 1700000001))); expected=9001; created=1700000000.0; want='different_process' }},
  @{{ name='new-process-owns-listener'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9001 1700000000.5))); expected=9001; created=1700000000.5; want='owned_by_expected_process' }},
  @{{ name='pid-reused'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9001 1700000010))); expected=9001; created=1700000000.5; want='identity_mismatch' }},
  @{{ name='wildcard-binding'; snap=(Snapshot 'available' @((Row '0.0.0.0' 9001 1700000000.5))); expected=9001; created=1700000000.5; want='address_mismatch' }},
  @{{ name='creation-time-missing'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9001 $null))); expected=9001; created=1700000000.5; want='identity_unknown' }},
  @{{ name='multiple-listeners'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9001 1700000000.5),(Row '::1' 9001 1700000000.5))); expected=9001; created=1700000000.5; want='ambiguous' }},
  @{{ name='wrong-port-record'; snap=(Snapshot 'available' @((Row '127.0.0.1' 9001 1700000000.5 8092))); expected=9001; created=1700000000.5; want='port_mismatch' }}
)
$out = @()
foreach ($case in $cases) {{
  $parameters = @{{ Snapshot=$case.snap }}
  if ($case.ContainsKey('expected')) {{ $parameters.ExpectedPid=[Nullable[int]]([int]$case.expected); $parameters.ExpectedCreateTime=[Nullable[double]]([double]$case.created) }}
  $decision = Resolve-TavciPortListenerDecision @parameters
  $out += [pscustomobject]@{{ name=$case.name; status=$decision.status; want=$case.want }}
}}
ConvertTo-Json -InputObject @($out) -Compress
"""
    result = _run_ps(_powershell(), script)
    assert result.returncode == 0, result.stdout + result.stderr
    decisions = json.loads(result.stdout.strip().splitlines()[-1])
    assert all(item["status"] == item["want"] for item in decisions), decisions


def test_port_owner_description_requires_matching_process_sidecar_not_model_alias(tmp_path):
    powershell = _powershell()
    helper = Path(__file__).resolve().parents[1] / "scripts" / "tavci_llama_runtime_helpers.ps1"
    helper_literal = str(helper).replace("'", "''")
    project = tmp_path / "owner project"
    logdir = project / "results" / "llama_logs"
    logdir.mkdir(parents=True)
    exe = tmp_path / "llama-server.exe"
    model = tmp_path / "model.gguf"
    projector = tmp_path / "mmproj.gguf"
    for path in (exe, model, projector):
        path.write_bytes(b"fixture")
    snapshot_path = tmp_path / "snapshot.json"
    snapshot = {"query_status":"available", "port":8091, "reason":None, "listeners":[{
        "local_address":"127.0.0.1", "local_port":8091, "pid":98123,
        "executable_path":str(exe), "command_line":f'"{exe}" --alias tavci-qwen2.5-vl-3b',
        "process_create_time_epoch":1700000000.5,
    }]}
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    def describe() -> subprocess.CompletedProcess[str]:
        s = f"""
. '{helper_literal}'
$s = Get-Content -LiteralPath '{str(snapshot_path).replace("'", "''")}' -Raw | ConvertFrom-Json
Get-TavciPortOwnerDescription -Snapshot $s -ExpectedExecutable '{str(exe).replace("'", "''")}' -ExpectedModel '{str(model).replace("'", "''")}' -ExpectedProjector '{str(projector).replace("'", "''")}' -ProjectRoot '{str(project).replace("'", "''")}'
"""
        return _run_ps(powershell, s)
    first = describe()
    assert first.returncode == 0, first.stderr
    assert "ownership remains unverified" in first.stdout
    assert "appears project-owned" not in first.stdout

    sidecar = {
        "schema_version":3, "server_pid":98123, "host":"127.0.0.1", "port":8091,
        "launch_id":"fixture-launch", "process_create_time_epoch":1700000000.5,
        "executable_path":str(exe), "model_path":str(model), "projector_path":str(projector),
    }
    (logdir / "fixture.runtime.json").write_text(json.dumps(sidecar), encoding="utf-8")
    second = describe()
    assert second.returncode == 0, second.stderr
    assert "appears project-owned" in second.stdout


def test_production_listener_snapshot_observes_only_a_test_owned_local_socket():
    powershell = _powershell()
    helper = Path(__file__).resolve().parents[1] / "scripts" / "tavci_llama_runtime_helpers.ps1"
    helper_literal = str(helper).replace("'", "''")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        script = f". '{helper_literal}'; Get-TavciLoopbackListenerSnapshot -Port {port} | ConvertTo-Json -Depth 5 -Compress"
        result = _run_ps(powershell, script)
        assert result.returncode == 0, result.stdout + result.stderr
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        if (payload.get("query_status") == "unknown"
                and "access to a cim resource was not available" in str(payload.get("reason", "")).lower()):
            pytest.skip("host policy denies Get-NetTCPConnection CIM access; live listener enumeration is unavailable")
        assert payload["query_status"] == "available", payload
        rows = payload["listeners"]
        if isinstance(rows, dict):
            rows = [rows]
        assert len(rows) == 1, payload
        assert rows[0]["local_address"] == "127.0.0.1"
        assert rows[0]["pid"] == os.getpid()
        assert rows[0]["local_port"] == port


def test_launcher_checks_process_exit_and_listener_identity_before_and_after_health():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "start_qwen3b_gguf.ps1").read_text(encoding="utf-8")
    start_process = launcher.index("Start-Process -FilePath")
    process_exit = launcher.index("if ($process.HasExited)", start_process)
    pre_health_listener = launcher.index("Get-TavciLoopbackListenerSnapshot -Port $port", process_exit)
    health_probe = launcher.index("Invoke-RestMethod -Uri \"http://127.0.0.1:$port/health\"", pre_health_listener)
    post_health_listener = launcher.index("$confirmedSnapshot = Get-TavciLoopbackListenerSnapshot -Port $port", health_probe)
    post_identity_check = launcher.index("Assert-TavciPostStartListenerIdentity", post_health_listener)
    assert start_process < process_exit < pre_health_listener < health_probe < post_health_listener < post_identity_check
    assert "if ($preflightDecision.status -ne 'free')" in launcher
    assert "No server was started." in launcher
