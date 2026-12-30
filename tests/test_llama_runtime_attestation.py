from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

import pytest

from src.llama_runtime_attestation import (
    LLAMA_CPP_BUILD_ID,
    _REQUIRED_LOADED_DLLS,
    collect_binary_component_identities,
    copy_file_snapshot,
    sha256_file,
    sidecar_log_hash_matches,
    validate_binary_component_inventory,
)
from src.llama_runtime_evidence import (
    parse_cuda_device_initialization,
    parse_model_layer_offload,
    reject_unverified_projector_log_placement,
)


def test_sha256_and_bounded_log_snapshot_are_exact(tmp_path):
    source = tmp_path / "capture.log"
    destination = tmp_path / "snapshot.log"
    payload = b"line 1\r\n" + (b"x" * (1024 * 1024 + 17))
    source.write_bytes(payload)
    identity = copy_file_snapshot(source, destination)
    assert destination.read_bytes() == payload
    assert identity["size_bytes"] == len(payload)
    assert identity["sha256"] == hashlib.sha256(payload).hexdigest()
    assert sha256_file(destination) == identity["sha256"]
    with pytest.raises(FileExistsError):
        copy_file_snapshot(source, destination)


def test_sidecar_snapshot_hash_detects_stale_or_modified_logs(tmp_path):
    log = tmp_path / "startup.log"
    log.write_text("immutable startup fixture", encoding="utf-8")
    record = copy_file_snapshot(log, tmp_path / "startup.snapshot.log")
    sidecar = {"startup_log_snapshots": {"stderr": record}}
    assert sidecar_log_hash_matches(sidecar, "stderr")
    Path(record["path"]).write_text("changed", encoding="utf-8")
    assert not sidecar_log_hash_matches(sidecar, "stderr")


def test_binary_inventory_distinguishes_present_from_actually_loaded(tmp_path):
    exe = tmp_path / "llama-server.exe"
    exe.write_bytes(b"fixture executable")
    module_dir = tmp_path / "runtime"
    module_dir.mkdir()
    loaded_paths = []
    for name in _REQUIRED_LOADED_DLLS:
        path = module_dir / name
        path.write_bytes((name + " fixture").encode())
        loaded_paths.append(str(path))
    for name in ("cudart64_13.dll", "ggml-rpc.dll", "libomp.dll"):
        location = exe.parent / name if name == "cudart64_13.dll" else module_dir / name
        location.write_bytes((name + " fixture").encode())
    loaded_paths.extend(str(module_dir / name) for name in ("cublas64_13.dll", "cublasLt64_13.dll"))

    inventory = collect_binary_component_identities(exe, 42, loaded_paths=loaded_paths)
    assert validate_binary_component_inventory(inventory) == []
    modules = {row["name"]: row for row in inventory["modules"]}
    assert modules["ggml-cuda.dll"]["loaded"] is True
    assert modules["cudart64_13.dll"]["loaded"] is False

    modules["ggml-cuda.dll"]["loaded"] = False
    assert any("not proven loaded: ggml-cuda.dll" in issue
               for issue in validate_binary_component_inventory(inventory))


def test_cuda_initialization_requires_one_build_bound_nonzero_device_record():
    fixture = Path(__file__).parent / "fixtures" / "llama_cuda" / "cuda_device_discovery.synthetic.log"
    good = fixture.read_text(encoding="utf-8").strip()
    evidence = parse_cuda_device_initialization(good, LLAMA_CPP_BUILD_ID)
    assert evidence["device_count"] == 1
    assert evidence["reported_total_vram_mib"] == 8188
    assert evidence["source_log_line"] == good


@pytest.mark.parametrize("log_text", [
    "",
    "CUDA backend registered",
    "loaded ggml-cuda.dll; found 1 CUDA devices",
    "ggml_cuda_init: found 0 CUDA devices (Total VRAM: 8188 MiB):",
    "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 0 MiB):",
    "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):\n"
    "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):",
    "CUDA initialization failed\nggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):",
])
def test_cuda_initialization_rejects_missing_zero_duplicate_or_contradictory_records(log_text):
    with pytest.raises(ValueError):
        parse_cuda_device_initialization(log_text, LLAMA_CPP_BUILD_ID)


@pytest.mark.parametrize("signal", [
    "ggml-cuda.dll loaded; cublas64_13.dll present",
    "nvidia-smi lists llama-server PID with 5000 MiB",
    "free VRAM decreased by 2500 MiB after model load",
    "--n-gpu-layers 99 was requested",
])
def test_binary_gpu_process_vram_delta_or_request_alone_is_not_cuda_initialization(signal):
    with pytest.raises(ValueError):
        parse_cuda_device_initialization(signal, LLAMA_CPP_BUILD_ID)


def test_cuda_evidence_parser_rejects_unknown_build():
    with pytest.raises(ValueError, match="no verified CUDA startup-log profile"):
        parse_cuda_device_initialization(
            "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):", "other-build")


def test_layer_offload_requires_one_valid_actual_count_in_model_load_scope():
    fixture = Path(__file__).parent / "fixtures" / "llama_cuda" / "model_layer_offload.synthetic.log"
    evidence = parse_model_layer_offload(fixture.read_text(encoding="utf-8"), LLAMA_CPP_BUILD_ID)
    assert evidence["actual_gpu_layers_offloaded"] == 27
    assert evidence["total_model_layers"] == 27


@pytest.mark.parametrize("section", [
    "",
    "load_model: loading model 'approved.gguf'",
    "offloaded 28/27 layers to GPU",
    "offloaded 27/0 layers to GPU",
    "offloaded 27/27 layers to GPU\noffloaded 27/27 layers to GPU",
])
def test_layer_offload_rejects_missing_invalid_or_duplicate_records(section):
    with pytest.raises(ValueError):
        parse_model_layer_offload(section, LLAMA_CPP_BUILD_ID)


def test_layer_policy_uses_observed_counts_and_never_confuses_requested_99_with_actual_placement():
    from scripts.run_tavci_conditions import _validate_model_layer_placement

    measured = {"actual_gpu_layers_offloaded": 27, "total_model_layers": 27}
    assert _validate_model_layer_placement(measured, {
        "cuda_minimum_actual_gpu_layers": 1, "cuda_require_full_model_offload": True}) == (27, 27)
    with pytest.raises(RuntimeError, match="actual model-layer placement"):
        _validate_model_layer_placement({"requested_gpu_layers": 99}, {
            "cuda_minimum_actual_gpu_layers": 1})
    with pytest.raises(RuntimeError, match="minimum actual model-layer"):
        _validate_model_layer_placement({"actual_gpu_layers_offloaded": 0, "total_model_layers": 27}, {
            "cuda_minimum_actual_gpu_layers": 1})
    with pytest.raises(RuntimeError, match="requires explicit full"):
        _validate_model_layer_placement({"actual_gpu_layers_offloaded": 20, "total_model_layers": 27}, {
            "cuda_minimum_actual_gpu_layers": 1, "cuda_require_full_model_offload": True})


@pytest.mark.parametrize("projector_message", [
    "multimodal projector loaded on CUDA0",
    "multimodal projector allocated on CUDA0",
    "projector placement confirmed on GPU0",
    "mmproj offloaded to GPU",
])
def test_projector_positive_looking_text_is_not_attestation(projector_message):
    projector = "C:/approved/mmproj.gguf"
    if projector_message == "multimodal projector allocated on CUDA0":
        fixture = Path(__file__).parent / "fixtures" / "llama_cuda" / "projector_claimed_success.synthetic.log"
        projector_section = fixture.read_text(encoding="utf-8")
        projector = "fixture/mmproj.gguf"
    else:
        projector_section = f"loading multimodal projector '{projector}'\n{projector_message}"
    with pytest.raises(ValueError, match="no verified projector GPU-placement"):
        reject_unverified_projector_log_placement(
            projector_section,
            projector, LLAMA_CPP_BUILD_ID)


@pytest.mark.parametrize("section", [
    "",
    "CUDA backend initialized; projector allocated on CUDA0",
    "loading a different projector.gguf\nprojector allocated on CUDA0",
])
def test_projector_missing_or_wrong_identity_fails_closed(section):
    with pytest.raises(ValueError):
        reject_unverified_projector_log_placement(
            section, "C:/approved/mmproj.gguf", LLAMA_CPP_BUILD_ID)


def test_projector_evidence_profile_is_build_scoped():
    with pytest.raises(ValueError, match="unreviewed"):
        reject_unverified_projector_log_placement(
            "loading C:/approved/mmproj.gguf", "C:/approved/mmproj.gguf", "other-build")


def _run_powershell(script: str) -> subprocess.CompletedProcess[str]:
    powershell = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell is unavailable on this platform")
    return subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-NonInteractive", "-Command", script],
                          text=True, capture_output=True, timeout=30, check=False)


def test_powershell_launcher_and_helper_parse_as_ast():
    powershell = shutil.which("powershell.exe") or shutil.which("pwsh")
    if not powershell:
        pytest.skip("PowerShell is unavailable on this platform")
    root = Path(__file__).resolve().parents[1]
    files = [root / "scripts" / "start_qwen3b_gguf.ps1",
             root / "scripts" / "tavci_llama_runtime_helpers.ps1"]
    file_args = ",".join("'" + str(path).replace("'", "''") + "'" for path in files)
    script = f"""
$errors = $null
foreach ($path in @({file_args})) {{
  $tokens = $null
  $errors = $null
  [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors) | Out-Null
  if ($errors.Count -gt 0) {{ $errors | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}
}}
"""
    result = subprocess.run([powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-NonInteractive", "-Command", script],
                            text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_powershell_resource_floor_and_diagnostic_options_are_explicit():
    root = Path(__file__).resolve().parents[1]
    helper = root / "scripts" / "tavci_llama_runtime_helpers.ps1"
    helper_path = str(helper).replace("'", "''")
    script = f"""
. '{helper_path}'
$diagArgs = @(Get-TavciDiagnosticArguments -DiagnosticLogging)
if (($diagArgs -join ',') -ne '-lv,5') {{ exit 2 }}
if (@(Get-TavciDiagnosticArguments).Count -ne 0) {{ exit 5 }}
try {{ Assert-TavciLogVerbosity -Verbosity 6; exit 3 }} catch {{}}
try {{ Assert-TavciAvailableRamFloor -AvailableGiB 3.99 -MinimumGiB 4.0; exit 4 }} catch {{}}
Assert-TavciAvailableRamFloor -AvailableGiB 4.0 -MinimumGiB 4.0
$realRam = Get-TavciAvailableRamGiB
if ($realRam -le 0 -or [double]::IsNaN($realRam) -or [double]::IsInfinity($realRam)) {{ exit 6 }}
$id1 = New-TavciLaunchIdentity
$id2 = New-TavciLaunchIdentity
if ($id1 -eq $id2) {{ exit 7 }}
"""
    result = _run_powershell(script)
    assert result.returncode == 0, result.stdout + result.stderr


def test_launcher_plan_only_exits_before_resources_ports_or_process_start():
    root = Path(__file__).resolve().parents[1]
    launcher = (root / "scripts" / "start_qwen3b_gguf.ps1").read_text(encoding="utf-8")
    plan_branch = launcher.index("if ($PlanOnly)")
    plan_exit = launcher.index("exit 0", plan_branch)
    process_start = launcher.index("Start-Process -FilePath")
    assert plan_branch < plan_exit < process_start
    assert "New-TavciQwenLaunchPlan" in launcher
    assert "Write-TavciQwenLaunchPlan" in launcher
    for runtime_action in ("Get-TavciAvailableRamGiB", "Get-TavciLoopbackListenerSnapshot", "$nvidia.Source"):
        assert launcher.index(runtime_action) > plan_exit
    assert "[switch]$DiagnosticLogging" in launcher
    assert "Get-TavciDiagnosticArguments -DiagnosticLogging:$DiagnosticLogging" in launcher
    assert "-RedirectStandardOutput $rawStdoutLog" in launcher
    assert "-RedirectStandardError $rawStderrLog" in launcher
    assert "New-TavciLaunchIdentity" in launcher
    helper = (root / "scripts" / "tavci_llama_runtime_helpers.ps1").read_text(encoding="utf-8")
    assert "[Math]::Max(2.0, $ConfiguredMinimumGiB)" in helper
    assert "Assert-TavciAvailableRamFloor -AvailableGiB $availableRamGiB -MinimumGiB 4.0" in launcher
    assert "Assert-TavciVramFloor" in launcher
    assert "Resolve-TavciPortListenerDecision" in launcher
    assert "Assert-TavciPostStartListenerIdentity" in launcher


@pytest.mark.parametrize(("free_gib", "total_gib", "configured", "expected_code", "expected_text"), [
    (1.99, 8.0, 1.0, 1, "Insufficient free VRAM"),
    (2.0, 8.0, 1.0, 0, "2"),  # configuration cannot lower the mandatory floor
    (3.0, 8.0, 3.0, 0, "3"),  # stricter configured floor is retained
    (9.0, 8.0, 2.0, 1, "inconsistent"),
    (2.0, 0.0, 2.0, 1, "inconsistent"),
])
def test_powershell_vram_floor_is_fail_closed_and_never_below_two_gib(
        free_gib, total_gib, configured, expected_code, expected_text):
    helper = Path(__file__).resolve().parents[1] / "scripts" / "tavci_llama_runtime_helpers.ps1"
    helper_path = str(helper).replace("'", "''")
    script = f"""
. '{helper_path}'
try {{
  $minimum = Assert-TavciVramFloor -FreeGiB {free_gib} -TotalGiB {total_gib} -ConfiguredMinimumGiB {configured}
  Write-Output $minimum
}} catch {{ Write-Error $_.Exception.Message; exit 1 }}
"""
    result = _run_powershell(script)
    assert (result.returncode == 0) == (expected_code == 0), result.stdout + result.stderr
    assert expected_text in (result.stdout + result.stderr)


def test_valid_synthetic_cuda_and_full_layer_chain_still_blocks_at_projector_gate():
    from scripts.run_tavci_conditions import _validate_cuda_placement_evidence_then_projector_gate
    from src.llama_runtime_evidence import PROJECTOR_GPU_ATTESTATION_SUPPORTED

    model_path = "C:/fixtures/Qwen2.5-VL-3B.gguf"
    projector_path = "C:/fixtures/mmproj-Qwen2.5-VL-3B.gguf"
    log = "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):"
    model_section = (
        f"load_model: loading model '{model_path}'\n"
        "load_model: offloaded 27/27 layers to GPU\n"
    )
    projector_section = f"load_model: loaded multimodal model, '{projector_path}'\n"
    assert PROJECTOR_GPU_ATTESTATION_SUPPORTED is False
    with pytest.raises(RuntimeError, match="no verified projector GPU-placement"):
        _validate_cuda_placement_evidence_then_projector_gate(
            log, model_section, projector_section, model_path, projector_path,
            LLAMA_CPP_BUILD_ID,
            {"cuda_minimum_actual_gpu_layers": 1, "cuda_require_full_model_offload": True},
        )


def test_exact_qwen_load_sections_bind_layers_and_projector_to_one_event_and_exclude_appended_lines():
    from scripts.run_tavci_conditions import _llama_load_event_sections

    model = "C:/models with spaces/Qwen2.5-VL-3B.gguf"
    projector = "C:/models with spaces/mmproj-Qwen2.5-VL-3B.gguf"
    log = "\n".join([
        "ggml_cuda_init: found 1 CUDA devices (Total VRAM: 8188 MiB):",
        f"load_model: loading model '{model}'",
        "load_model: offloaded 27/27 layers to GPU",
        f"load_model: loaded multimodal model, '{projector}'",
        "projector allocated on CUDA0 (unverified phrase)",
        "load_model: initializing, n_slots = 1",
        "server_run_i: model loaded",
        "server_on_li: listening on http://127.0.0.1:8091",
        "offloaded 999/999 layers to GPU",
        "multimodal projector placement confirmed on GPU0",
    ])
    model_section, projector_section = _llama_load_event_sections(log, model, projector)
    assert model in model_section and projector not in model_section
    assert "offloaded 27/27 layers to GPU" in model_section
    assert "999/999" not in model_section
    assert projector in projector_section and "projector allocated on CUDA0" in projector_section
    assert "placement confirmed on GPU0" not in projector_section
    assert parse_model_layer_offload(model_section, LLAMA_CPP_BUILD_ID)["actual_gpu_layers_offloaded"] == 27
    with pytest.raises(ValueError, match="no verified projector GPU-placement"):
        reject_unverified_projector_log_placement(projector_section, projector, LLAMA_CPP_BUILD_ID)


@pytest.mark.parametrize("mutation", [
    "duplicate-model-anchor",
    "duplicate-projector-anchor",
    "model-path-lookalike-only",
    "projector-path-lookalike-only",
    "projector-before-model",
    "readiness-before-projector",
    "missing-readiness-boundary",
])
def test_qwen_load_section_parser_rejects_ambiguous_stale_or_malformed_events(mutation):
    from scripts.run_tavci_conditions import _llama_load_event_sections

    model = "C:/models/Qwen.gguf"
    projector = "C:/models/mmproj.gguf"
    base = [
        f"load_model: loading model '{model}'",
        "load_model: offloaded 27/27 layers to GPU",
        f"load_model: loaded multimodal model, '{projector}'",
        "load_model: initializing, n_slots = 1",
        "server_run_i: model loaded",
        "server_on_li: listening on http://127.0.0.1:8091",
    ]
    if mutation == "duplicate-model-anchor":
        base.insert(1, f"load_model: loading model '{model}' again")
    elif mutation == "duplicate-projector-anchor":
        base.insert(4, f"load_model: loaded multimodal model, '{projector}' again")
    elif mutation == "model-path-lookalike-only":
        base[0] = f"load_model: loading model '{model}.backup'"
    elif mutation == "projector-path-lookalike-only":
        base[2] = f"load_model: loaded multimodal model, '{projector}.bak'"
    elif mutation == "projector-before-model":
        base[0], base[2] = base[2], base[0]
    elif mutation == "readiness-before-projector":
        base[2], base[5] = base[5], base[2]
    elif mutation == "missing-readiness-boundary":
        base = base[:3]
    with pytest.raises(RuntimeError):
        _llama_load_event_sections("\\n".join(base), model, projector)
