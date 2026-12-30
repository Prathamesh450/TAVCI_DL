[CmdletBinding()]
param(
    [string]$ConfigPath = '',
    [switch]$PlanOnly,
    [switch]$DiagnosticLogging
)

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tavci_llama_runtime_helpers.ps1')
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$plan = New-TavciQwenLaunchPlan -ProjectRoot $projectRoot -ConfigPath $ConfigPath `
    -ServerExeCandidate $env:EAIC_LLAMA_SERVER -GgufRootOverride $env:EAIC_GGUF_DIR `
    -DiagnosticLogging:$DiagnosticLogging

if ($PlanOnly) {
    Write-TavciQwenLaunchPlan -Plan $plan
    if ($plan.blockers.Count -gt 0) { exit 2 }
    exit 0
}
if ($plan.blockers.Count -gt 0) {
    throw ("Launch plan is blocked: " + [string]::Join('; ', [string[]]$plan.blockers))
}

$config = $plan.config
$serverExe = [string]$plan.server_executable
$modelPath = [string]$plan.model_path
$projectorPath = [string]$plan.projector_path
$port = [int]$plan.port
$alias = [string]$plan.alias
$context = [int]$plan.context_size
$gpuLayers = [int]$plan.gpu_layers
$parallel = [int]$plan.parallel
$mmprojOffload = [bool]$plan.mmproj_offload
$arguments = [string[]]$plan.arguments
$argumentLine = [string]::Join(' ', [string[]](@($arguments | ForEach-Object { ConvertTo-TavciDisplayArgument -Value ([string]$_) })))

# Refuse a pre-existing listener before resource checks or endpoint probes. Alias
# and health are deliberately not treated as proof that this launch owns a port.
$preflightListener = Get-TavciLoopbackListenerSnapshot -Port $port
$preflightDecision = Resolve-TavciPortListenerDecision -Snapshot $preflightListener
if ($preflightDecision.status -ne 'free') {
    $owner = Get-TavciPortOwnerDescription -Snapshot $preflightListener -ExpectedExecutable $serverExe `
        -ExpectedModel $modelPath -ExpectedProjector $projectorPath -ProjectRoot $projectRoot
    throw ("Port 127.0.0.1:{0} is not confirmed free ({1}). {2} No server was started." -f $port, $preflightDecision.status, $owner)
}

$availableRamGiB = Get-TavciAvailableRamGiB
Assert-TavciAvailableRamFloor -AvailableGiB $availableRamGiB -MinimumGiB 4.0
$nvidiaCandidate = $env:EAIC_NVIDIA_SMI
if ($nvidiaCandidate -and (Test-Path -LiteralPath $nvidiaCandidate -PathType Leaf)) {
    $nvidia = Get-Command (Resolve-Path -LiteralPath $nvidiaCandidate).Path -CommandType Application -ErrorAction SilentlyContinue
} else {
    $nvidia = Get-Command 'nvidia-smi.exe' -CommandType Application -ErrorAction SilentlyContinue
    if (-not $nvidia) { $nvidia = Get-Command 'nvidia-smi' -CommandType Application -ErrorAction SilentlyContinue }
}
if (-not $nvidia -or -not $nvidia.Source) { throw 'nvidia-smi is required to verify free VRAM before launch. No server was started.' }
$vramRows = @(& $nvidia.Source '--id=0' '--query-gpu=memory.free,memory.total' '--format=csv,noheader,nounits')
$nvidiaExitCode = $LASTEXITCODE
if ($nvidiaExitCode -ne 0) { throw "nvidia-smi exited with code $nvidiaExitCode while querying GPU memory. No server was started." }
$vramLines = @($vramRows | ForEach-Object { ([string]$_).Trim() } | Where-Object { $_.Length -gt 0 })
if ($vramLines.Count -ne 1) { throw 'nvidia-smi must return exactly one nonempty GPU memory row. No server was started.' }
if ($vramLines[0] -notmatch '^([0-9]+)\s*,\s*([0-9]+)$') {
    throw "Unexpected nvidia-smi memory output '$($vramLines[0])'; expected two integer MiB values. No server was started."
}
$freeVramMib = [double]$Matches[1]
$totalVramMib = [double]$Matches[2]
$freeVramGib = $freeVramMib / 1024.0
$totalVramGib = $totalVramMib / 1024.0
$minimumVramGib = Assert-TavciVramFloor -FreeGiB $freeVramGib -TotalGiB $totalVramGib `
    -ConfiguredMinimumGiB ([double]$plan.minimum_free_vram_gib)

Write-Host 'TAVCI Qwen2.5-VL-3B launch preflight passed.'
Write-Host ("Executable: {0}" -f $serverExe)
Write-Host ("Model: {0} (Q4_K_M)" -f $modelPath)
Write-Host ("Projector: {0} (Q8_0)" -f $projectorPath)
Write-Host ("Available host RAM: {0:N2} GiB; required minimum 4.00 GiB" -f $availableRamGiB)
Write-Host ("VRAM: {0:N2} / {1:N2} GiB free before launch; required minimum {2:N2} GiB" -f $freeVramGib, $totalVramGib, $minimumVramGib)
Write-Host ("Host: 127.0.0.1  Port: {0}  Alias: {1}  Context: {2}  GPU layers requested: {3}  mmproj offload: {4}  Parallel: {5}" -f $port, $alias, $context, $gpuLayers, $mmprojOffload, $parallel)
if ($DiagnosticLogging) { Write-Host 'Diagnostic logging: enabled; llama.cpp -lv 5; stdout and stderr captured.' }
else { Write-Host 'Diagnostic logging: disabled; build default is preserved.' }
Write-Host ("Command: {0} {1}" -f (ConvertTo-TavciDisplayArgument -Value $serverExe), $argumentLine)

$logDirectory = Join-Path $projectRoot 'results\llama_logs'
New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
$launchId = New-TavciLaunchIdentity
$stem = "llama-qwen3b-$launchId"
$rawStdoutLog = Join-Path $logDirectory "$stem.capture.stdout.log"
$rawStderrLog = Join-Path $logDirectory "$stem.capture.stderr.log"
$stdoutLog = Join-Path $logDirectory "$stem.stdout.log"
$stderrLog = Join-Path $logDirectory "$stem.stderr.log"
$attestationPath = Join-Path $logDirectory "$stem.runtime.json"
$process = $null
try {
    $process = Start-Process -FilePath $serverExe -ArgumentList $argumentLine -WorkingDirectory $projectRoot `
        -WindowStyle Hidden -RedirectStandardOutput $rawStdoutLog -RedirectStandardError $rawStderrLog -PassThru
    $processInfo = Get-Process -Id $process.Id -ErrorAction Stop
    $processCreateTime = [double]([DateTimeOffset]$processInfo.StartTime.ToUniversalTime()).ToUnixTimeMilliseconds() / 1000.0
    Write-Host ("Started llama-server PID {0}; waiting for this exact process to own loopback port {1}." -f $process.Id, $port)

    $deadline = (Get-Date).AddSeconds(90)
    $healthy = $false
    while ((Get-Date) -lt $deadline) {
        if ($process.HasExited) { throw "New llama-server process exited with code $($process.ExitCode) before owning the port. Review capture logs." }
        $listenerSnapshot = Get-TavciLoopbackListenerSnapshot -Port $port
        $decision = Resolve-TavciPortListenerDecision -Snapshot $listenerSnapshot -ExpectedPid $process.Id -ExpectedCreateTime $processCreateTime
        if ($decision.status -eq 'free') { Start-Sleep -Milliseconds 300; continue }
        if ($decision.status -ne 'owned_by_expected_process') {
            $owner = Get-TavciPortOwnerDescription -Snapshot $listenerSnapshot -ExpectedExecutable $serverExe `
                -ExpectedModel $modelPath -ExpectedProjector $projectorPath -ProjectRoot $projectRoot
            throw ("Post-start listener identity mismatch ({0}): {1} {2}" -f $decision.status, $decision.reason, $owner)
        }
        try {
            $health = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health" -TimeoutSec 2
            $models = Invoke-RestMethod -Uri "http://127.0.0.1:$port/v1/models" -TimeoutSec 2
            $matchingModels = @($models.data | Where-Object { $_.id -eq $alias })
            if ($process.HasExited) { throw 'New llama-server process exited while endpoint requests were being checked.' }
            $confirmedSnapshot = Get-TavciLoopbackListenerSnapshot -Port $port
            Assert-TavciPostStartListenerIdentity -Snapshot $confirmedSnapshot -ExpectedPid $process.Id -ExpectedCreateTime $processCreateTime | Out-Null
            if (($health.status -eq 'ok') -and $matchingModels.Count -gt 0) { $healthy = $true; break }
        } catch {
            if ($process.HasExited) { throw }
            if ($_.Exception.Message -like 'Post-start listener identity check failed*') { throw }
            Start-Sleep -Milliseconds 300
        }
    }
    if (-not $healthy) { throw "New llama-server PID $($process.Id) did not own the listener and become healthy with alias $alias within 90 seconds." }

    $stdoutRecord = Copy-TavciLogSnapshot -SourcePath $rawStdoutLog -DestinationPath $stdoutLog
    $stderrRecord = Copy-TavciLogSnapshot -SourcePath $rawStderrLog -DestinationPath $stderrLog
    $modelRecord = Get-TavciFileIdentity -Path $modelPath
    $projectorRecord = Get-TavciFileIdentity -Path $projectorPath
    $executableRecord = Get-TavciFileIdentity -Path $serverExe
    $moduleRecords = @()
    $moduleMapStatus = 'available'
    $moduleNames = @('llama-server-impl.dll','llama-common.dll','llama.dll','mtmd.dll','ggml.dll','ggml-base.dll',
        'ggml-cuda.dll','ggml-rpc.dll','libomp.dll','cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll')
    $loadedModules = @{}
    try { foreach ($module in (Get-Process -Id $process.Id -ErrorAction Stop).Modules) { $loadedModules[[string]$module.ModuleName] = [string]$module.FileName } }
    catch { $moduleMapStatus = "unavailable:$($_.Exception.GetType().Name)" }
    foreach ($name in $moduleNames) {
        $modulePath = $null; $loaded = $false
        foreach ($key in $loadedModules.Keys) { if ([string]$key -ieq $name) { $modulePath = [string]$loadedModules[$key]; $loaded = $true; break } }
        if (-not $modulePath) {
            foreach ($candidate in @((Join-Path (Split-Path $serverExe -Parent) $name),(Join-Path (Join-Path (Split-Path $serverExe -Parent) 'llama.cpp') $name))) {
                if (Test-Path -LiteralPath $candidate -PathType Leaf) { $modulePath = (Resolve-Path -LiteralPath $candidate).Path; break }
            }
        }
        if ($modulePath -and (Test-Path -LiteralPath $modulePath -PathType Leaf)) {
            $record = Get-TavciFileIdentity -Path $modulePath
            $moduleRecords += [ordered]@{ name=$name; loaded=$loaded; path=$record.path; size_bytes=$record.size_bytes; sha256=$record.sha256 }
        } else { $moduleRecords += [ordered]@{ name=$name; loaded=$false; path=$null; size_bytes=$null; sha256=$null } }
    }
    $postAvailableRamGiB = Get-TavciAvailableRamGiB
    $postFreeVramGiB = $null; $postTotalVramGiB = $null; $postVramStatus = 'unavailable'
    try {
        $postRows = @(& $nvidia.Source '--id=0' '--query-gpu=memory.free,memory.total' '--format=csv,noheader,nounits')
        $postExitCode = $LASTEXITCODE
        $postLines = @($postRows | ForEach-Object { ([string]$_).Trim() } | Where-Object { $_.Length -gt 0 })
        if ($postExitCode -eq 0 -and $postLines.Count -eq 1 -and $postLines[0] -match '^([0-9]+)\s*,\s*([0-9]+)$') {
            $postFreeVramGiB = [double]$Matches[1] / 1024.0; $postTotalVramGiB = [double]$Matches[2] / 1024.0; $postVramStatus = 'measured'
        }
    } catch { }
    $props = $null
    try { $props = Invoke-RestMethod -Uri "http://127.0.0.1:$port/props" -TimeoutSec 5 } catch { }
    $buildId = if ($props -and $props.build_info -is [string]) { [string]$props.build_info } else { $null }
    $runtimeAttestation = [ordered]@{
        schema_version=3; launch_id=$launchId; started_at_utc=[DateTime]::UtcNow.ToString('o');
        server_pid=[int]$process.Id; process_create_time_epoch=$processCreateTime
        executable_path=$executableRecord.path; executable_sha256=$executableRecord.sha256; server_build_id=$buildId
        host='127.0.0.1'; port=$port; alias=$alias; model_path=$modelRecord.path; model_sha256=$modelRecord.sha256; model_size_bytes=$modelRecord.size_bytes
        projector_path=$projectorRecord.path; projector_sha256=$projectorRecord.sha256; projector_size_bytes=$projectorRecord.size_bytes
        context_size=$context; gpu_layers_requested=$gpuLayers; mmproj_offload_requested=$mmprojOffload; parallel=$parallel
        effective_command_line=@($serverExe)+@($arguments)
        diagnostic_logging=[ordered]@{ enabled=[bool]$DiagnosticLogging; verbosity=$(if ($DiagnosticLogging) {5} else {$null}); arguments=@(Get-TavciDiagnosticArguments -DiagnosticLogging:$DiagnosticLogging) }
        stdout_log=$stdoutLog; stderr_log=$stderrLog; stdout_capture_log=$rawStdoutLog; stderr_capture_log=$rawStderrLog
        startup_log_snapshots=[ordered]@{ stdout=$stdoutRecord; stderr=$stderrRecord }
        binary_component_inventory=[ordered]@{ module_map_status=$moduleMapStatus; modules=@($moduleRecords) }
        resources=[ordered]@{
            pre_launch=[ordered]@{ host_ram_available_gib=$availableRamGiB; gpu_vram_free_gib=$freeVramGib; gpu_vram_total_gib=$totalVramGib }
            post_model_load=[ordered]@{ host_ram_available_gib=$postAvailableRamGiB; gpu_vram_free_gib=$postFreeVramGiB; gpu_vram_total_gib=$postTotalVramGiB; gpu_status=$postVramStatus }
            required_floors=[ordered]@{ host_ram_available_gib=4.0; gpu_vram_free_gib=$minimumVramGib }
            post_load_gate_status=$(if ($postAvailableRamGiB -ge 4.0 -and $postFreeVramGiB -ne $null -and $postFreeVramGiB -ge $minimumVramGib) {'passed'} else {'not_ready'})
        }
        placement_attestation=[ordered]@{ cuda_initialization='not_attested_by_launcher'; model_layer_placement='not_attested_by_launcher'; projector_placement='not_attested_by_launcher' }
    }
    # Keep runtime sidecars under the project log folder, with atomic replacement.
    $temporary = "$attestationPath.tmp"
    $json = $runtimeAttestation | ConvertTo-Json -Depth 9
    [IO.File]::WriteAllText($temporary, $json, (New-Object Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $temporary -Destination $attestationPath -Force
} catch {
    if ($process -and -not $process.HasExited) { Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue }
    throw "New llama-server process failed verified startup; only newly started PID $(if ($process) {$process.Id} else {'(none)'}) was stopped. $($_.Exception.Message)"
}
Write-Host ("Healthy loopback server PID {0}; startup snapshots: {1} and {2}; runtime identity: {3}" -f $process.Id, $stdoutLog, $stderrLog, $attestationPath)
if ($runtimeAttestation.resources.post_load_gate_status -ne 'passed') {
    Write-Warning ("Server is healthy but post-load resources do not pass required 4 GiB RAM / {0:N2} GiB VRAM floors. Do not run inference." -f $minimumVramGib)
} else { Write-Host 'Post-load resource floors pass. CUDA initialization and placement still require separate runtime attestation.' }
Write-Host 'You may now close the Streamlit app; this server was started as a separate process.'
