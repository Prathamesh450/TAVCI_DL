Set-StrictMode -Version Latest

function Get-TavciAvailableRamGiB {
    if (-not ("TavciNativeMemoryStatus202611" -as [type])) {
        Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
[StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
public class TavciMemoryStatusEx202611 {
    public uint dwLength = (uint)Marshal.SizeOf(typeof(TavciMemoryStatusEx202611));
    public uint dwMemoryLoad;
    public ulong ullTotalPhys;
    public ulong ullAvailPhys;
    public ulong ullTotalPageFile;
    public ulong ullAvailPageFile;
    public ulong ullTotalVirtual;
    public ulong ullAvailVirtual;
    public ulong ullAvailExtendedVirtual;
}
public static class TavciNativeMemoryStatus202611 {
    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static extern bool GlobalMemoryStatusEx([In, Out] TavciMemoryStatusEx202611 buffer);
}
"@
    }
    $status = New-Object TavciMemoryStatusEx202611
    if (-not [TavciNativeMemoryStatus202611]::GlobalMemoryStatusEx($status)) {
        throw "Windows did not provide an available-memory reading (Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error()))."
    }
    return [double]$status.ullAvailPhys / [double](1024L * 1024L * 1024L)
}

function Assert-TavciAvailableRamFloor {
    param(
        [Parameter(Mandatory = $true)][double]$AvailableGiB,
        [double]$MinimumGiB = 4.0
    )
    if ([double]::IsNaN($AvailableGiB) -or [double]::IsInfinity($AvailableGiB) -or $AvailableGiB -lt $MinimumGiB) {
        throw ("Insufficient available host RAM: {0:N2} GiB available; {1:N2} GiB required. No server was started." -f $AvailableGiB, $MinimumGiB)
    }
}

function Assert-TavciVramFloor {
    param(
        [Parameter(Mandatory = $true)][double]$FreeGiB,
        [Parameter(Mandatory = $true)][double]$TotalGiB,
        [double]$ConfiguredMinimumGiB = 2.0
    )
    if ([double]::IsNaN($FreeGiB) -or [double]::IsInfinity($FreeGiB) -or
        [double]::IsNaN($TotalGiB) -or [double]::IsInfinity($TotalGiB) -or
        [double]::IsNaN($ConfiguredMinimumGiB) -or [double]::IsInfinity($ConfiguredMinimumGiB) -or
        $TotalGiB -le 0 -or $FreeGiB -lt 0 -or $FreeGiB -gt $TotalGiB) {
        throw "GPU memory readings are missing, non-finite or inconsistent. No server was started."
    }
    $minimumGiB = [Math]::Max(2.0, $ConfiguredMinimumGiB)
    if ($FreeGiB -lt $minimumGiB) {
        throw ("Insufficient free VRAM: {0:N2} GiB available, {1:N2} GiB required. No server was started." -f $FreeGiB, $minimumGiB)
    }
    return $minimumGiB
}

function Get-TavciDiagnosticArguments {
    param([switch]$DiagnosticLogging)
    if ($DiagnosticLogging) {
        Assert-TavciLogVerbosity -Verbosity 5
        return [string[]]@("-lv", "5")
    }
    return [string[]]@()
}

function Assert-TavciLogVerbosity {
    param([Parameter(Mandatory = $true)][int]$Verbosity)
    if ($Verbosity -lt 0 -or $Verbosity -gt 5) {
        throw "Unsupported llama.cpp verbosity '$Verbosity'. This reviewed build supports levels 0 through 5."
    }
}

function New-TavciLaunchIdentity {
    $stamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
    $suffix = [Guid]::NewGuid().ToString("N")
    return "$stamp-$suffix"
}

function Get-TavciFileIdentity {
    param([Parameter(Mandatory = $true)][string]$Path)
    $resolved = (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path
    $item = Get-Item -LiteralPath $resolved -ErrorAction Stop
    if ($item.PSIsContainer) { throw "Runtime identity path is not a file: $resolved" }
    $hash = (Get-FileHash -LiteralPath $resolved -Algorithm SHA256 -ErrorAction Stop).Hash.ToLowerInvariant()
    return [ordered]@{ path = $resolved; name = $item.Name; size_bytes = [long]$item.Length; sha256 = $hash }
}

function Copy-TavciLogSnapshot {
    param(
        [Parameter(Mandatory = $true)][string]$SourcePath,
        [Parameter(Mandatory = $true)][string]$DestinationPath
    )
    if (-not (Test-Path -LiteralPath $SourcePath -PathType Leaf)) {
        throw "Startup output capture is missing: $SourcePath"
    }
    $source = $null
    $destination = $null
    try {
        $source = [IO.File]::Open($SourcePath, [IO.FileMode]::Open, [IO.FileAccess]::Read,
            [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete)
        $remaining = [long]$source.Length
        $destination = [IO.File]::Open($DestinationPath, [IO.FileMode]::CreateNew,
            [IO.FileAccess]::Write, [IO.FileShare]::Read)
        $buffer = New-Object byte[] (1024 * 1024)
        while ($remaining -gt 0) {
            $requested = [int][Math]::Min([long]$buffer.Length, $remaining)
            $read = $source.Read($buffer, 0, $requested)
            if ($read -le 0) { throw "Startup output capture changed or ended during snapshot: $SourcePath" }
            $destination.Write($buffer, 0, $read)
            $remaining -= $read
        }
        $destination.Flush($true)
    } finally {
        if ($destination) { $destination.Dispose() }
        if ($source) { $source.Dispose() }
    }
    return Get-TavciFileIdentity -Path $DestinationPath
}

function Resolve-TavciPlanPath {
    param([Parameter(Mandatory = $true)][string]$Path,
          [Parameter(Mandatory = $true)][string]$BaseDirectory)
    if ([IO.Path]::IsPathRooted($Path)) { return [IO.Path]::GetFullPath($Path) }
    return [IO.Path]::GetFullPath((Join-Path $BaseDirectory $Path))
}

function ConvertTo-TavciDisplayArgument {
    param([AllowEmptyString()][string]$Value)
    # Launch paths/settings are controlled scalar values and Windows paths cannot
    # contain a quote. Quote every argument so the displayed command preserves
    # argument boundaries when project, model, or executable paths contain spaces.
    if ($Value.Contains('"')) { throw 'A launch argument contains an invalid quote character.' }
    return '"' + $Value + '"'
}

function New-TavciQwenLaunchPlan {
    param(
        [Parameter(Mandatory = $true)][string]$ProjectRoot,
        [string]$ConfigPath = '',
        [string]$ServerExeCandidate = '',
        [string]$GgufRootOverride = '',
        [switch]$DiagnosticLogging
    )
    $blockers = New-Object 'System.Collections.Generic.List[string]'
    $warnings = New-Object 'System.Collections.Generic.List[string]'
    $configObject = $null
    $resolvedConfig = $null
    $serverExe = $null
    $ggufRoot = $null
    $modelPath = $null
    $projectorPath = $null
    $arguments = @()
    $commandLine = $null
    $port = 8091
    $context = $null
    $gpuLayers = $null
    $parallel = $null
    $mmprojOffload = $null
    $minimumVram = 2.0
    $alias = 'tavci-qwen2.5-vl-3b'

    if (-not $ConfigPath) { $ConfigPath = 'configs\tavci_ablation.example.json' }
    try {
        $resolvedConfig = Resolve-TavciPlanPath -Path $ConfigPath -BaseDirectory $ProjectRoot
        if (-not (Test-Path -LiteralPath $resolvedConfig -PathType Leaf)) {
            $blockers.Add("Experiment configuration was not found: $resolvedConfig")
        } else {
            $parsed = Get-Content -LiteralPath $resolvedConfig -Raw -ErrorAction Stop | ConvertFrom-Json -ErrorAction Stop
            if (-not $parsed -or $parsed -is [System.Array] -or $parsed -is [string]) {
                $blockers.Add('Experiment configuration must be a JSON object.')
            } else { $configObject = $parsed }
        }
    } catch { $blockers.Add("Experiment configuration could not be resolved or parsed: $($_.Exception.Message)") }

    if ($configObject) {
        try { $port = [int]$configObject.port } catch { $blockers.Add('Configuration port is missing or invalid.') }
        if ($port -ne 8091) { $blockers.Add("Qwen3B pilot port must remain 8091; configuration specifies $port.") }
        try { $context = [int]$configObject.context_size; if ($context -lt 1) { throw 'must be positive' } }
        catch { $blockers.Add('Configuration context_size is missing or invalid.') }
        try { $gpuLayers = [int]$configObject.gpu_layers; if ($gpuLayers -lt 0) { throw 'must be nonnegative' } }
        catch { $blockers.Add('Configuration gpu_layers is missing or invalid.') }
        try { $parallel = [int]$configObject.parallel; if ($parallel -lt 1) { throw 'must be positive' } }
        catch { $blockers.Add('Configuration parallel is missing or invalid.') }
        if ($null -eq $configObject.mmproj_offload -or $configObject.mmproj_offload -isnot [bool]) {
            $blockers.Add('Configuration mmproj_offload must be an explicit Boolean.')
        } else { $mmprojOffload = [bool]$configObject.mmproj_offload }
        try {
            $minimumVram = [double]$configObject.minimum_free_vram_gib
            if ([double]::IsNaN($minimumVram) -or [double]::IsInfinity($minimumVram) -or $minimumVram -le 0) { throw 'must be finite and positive' }
        } catch { $blockers.Add('Configuration minimum_free_vram_gib is missing or invalid.') }
        if (-not $GgufRootOverride) { $GgufRootOverride = [string]$configObject.gguf_dir }
    }

    if (-not $ServerExeCandidate) { $ServerExeCandidate = 'llama-server.exe' }
    try {
        if ([IO.Path]::IsPathRooted($ServerExeCandidate) -or $ServerExeCandidate.Contains('\') -or $ServerExeCandidate.Contains('/')) {
            $candidatePath = Resolve-TavciPlanPath -Path $ServerExeCandidate -BaseDirectory $ProjectRoot
            if (Test-Path -LiteralPath $candidatePath -PathType Leaf) { $serverExe = (Resolve-Path -LiteralPath $candidatePath).Path }
            else { $blockers.Add("llama-server executable path was not found: $candidatePath") }
        } else {
            $command = Get-Command -Name $ServerExeCandidate -CommandType Application -ErrorAction SilentlyContinue
            if ($command -and $command.Source) { $serverExe = [string]$command.Source }
            else { $blockers.Add("llama-server executable was not found without executing it: $ServerExeCandidate") }
        }
    } catch { $blockers.Add("llama-server executable could not be resolved: $($_.Exception.Message)") }

    if (-not $GgufRootOverride) {
        $blockers.Add('No GGUF directory is configured (EAIC_GGUF_DIR or config.gguf_dir).')
    } else {
        try {
            $ggufRootCandidate = Resolve-TavciPlanPath -Path $GgufRootOverride -BaseDirectory $ProjectRoot
            if (-not (Test-Path -LiteralPath $ggufRootCandidate -PathType Container)) {
                $blockers.Add("GGUF directory was not found: $ggufRootCandidate")
            } else {
                $ggufRoot = (Resolve-Path -LiteralPath $ggufRootCandidate).Path
                $modelPath = Join-Path $ggufRoot 'Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf'
                $projectorPath = Join-Path $ggufRoot 'mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf'
                foreach ($artifact in @(@{ path = $modelPath; label = 'model' }, @{ path = $projectorPath; label = 'projector' })) {
                    if (-not (Test-Path -LiteralPath $artifact.path -PathType Leaf)) {
                        $blockers.Add("Required GGUF $($artifact.label) is missing: $($artifact.path)")
                        continue
                    }
                    try {
                        $stream = [IO.File]::OpenRead($artifact.path)
                        try { $header = New-Object byte[] 4; $read = $stream.Read($header, 0, 4) }
                        finally { $stream.Dispose() }
                        if ($read -ne 4 -or [Text.Encoding]::ASCII.GetString($header) -ne 'GGUF') {
                            $blockers.Add("Invalid GGUF header for $($artifact.label): $($artifact.path)")
                        }
                    } catch { $blockers.Add("Could not inspect GGUF $($artifact.label): $($_.Exception.Message)") }
                }
            }
        } catch { $blockers.Add("GGUF directory could not be resolved: $($_.Exception.Message)") }
    }

    if ($configObject -and $serverExe -and $modelPath -and $projectorPath -and
        $context -and $null -ne $gpuLayers -and $parallel -and $null -ne $mmprojOffload) {
        $arguments = @('--host', '127.0.0.1', '--port', [string]$port, '--model', [string]$modelPath,
            '--mmproj', [string]$projectorPath, '--ctx-size', [string]$context,
            '--n-gpu-layers', [string]$gpuLayers, '--parallel', [string]$parallel, '--alias', $alias)
        if ($mmprojOffload) { $arguments += '--mmproj-offload' } else { $arguments += '--no-mmproj-offload' }
        $diagnosticArguments = @(Get-TavciDiagnosticArguments -DiagnosticLogging:$DiagnosticLogging)
        if ($diagnosticArguments.Count -gt 0) { $arguments += $diagnosticArguments }
        try {
            $quoted = @($arguments | ForEach-Object { ConvertTo-TavciDisplayArgument -Value ([string]$_) })
            $commandLine = (ConvertTo-TavciDisplayArgument -Value ([string]$serverExe)) + ' ' + [string]::Join(' ', [string[]]$quoted)
        } catch { $blockers.Add("Launch command could not be safely rendered: $($_.Exception.Message)") }
    } else {
        $warnings.Add('The launch command is incomplete until all configuration, executable, and artifact inputs resolve.')
    }
    $warnings.Add('Plan-only does not query RAM/VRAM, inspect the port, execute nvidia-smi, contact endpoints, or create files.')
    $warnings.Add('An actual launch still enforces at least 4 GiB available RAM and 2 GiB free VRAM.')
    return [pscustomobject]@{
        config_path = $resolvedConfig; config = $configObject; server_executable = $serverExe
        gguf_root = $ggufRoot; model_path = $modelPath; projector_path = $projectorPath
        port = $port; alias = $alias; context_size = $context; gpu_layers = $gpuLayers
        parallel = $parallel; mmproj_offload = $mmprojOffload; minimum_free_vram_gib = $minimumVram
        arguments = [string[]]$arguments; command_line = $commandLine
        blockers = [string[]]$blockers.ToArray(); warnings = [string[]]$warnings.ToArray()
    }
}

function Write-TavciQwenLaunchPlan {
    param([Parameter(Mandatory = $true)]$Plan)
    Write-Host 'TAVCI Qwen2.5-VL-3B launch plan'
    Write-Host ("Configuration: {0}" -f $(if ($Plan.config_path) { $Plan.config_path } else { '(unresolved)' }))
    Write-Host ("Executable: {0}" -f $(if ($Plan.server_executable) { $Plan.server_executable } else { '(unresolved)' }))
    Write-Host ("Model: {0}" -f $(if ($Plan.model_path) { $Plan.model_path } else { '(unresolved)' }))
    Write-Host ("Projector: {0}" -f $(if ($Plan.projector_path) { $Plan.projector_path } else { '(unresolved)' }))
    Write-Host ("Host: 127.0.0.1  Port: {0}  Alias: {1}  Context: {2}  GPU layers requested: {3}  mmproj offload: {4}  Parallel: {5}" -f $Plan.port, $Plan.alias, $Plan.context_size, $Plan.gpu_layers, $Plan.mmproj_offload, $Plan.parallel)
    if ($Plan.command_line) { Write-Host ("Command: {0}" -f $Plan.command_line) }
    foreach ($warning in $Plan.warnings) { Write-Warning $warning }
    foreach ($blocker in $Plan.blockers) { Write-Error -Message ("Plan blocker: {0}" -f $blocker) -ErrorAction Continue }
    if ($Plan.blockers.Count -eq 0) { Write-Host 'Plan-only mode; no server, helper executable, telemetry command, endpoint, or socket was invoked.' }
    else { Write-Host 'Plan-only mode; plan is blocked and no process, telemetry command, endpoint, or socket was invoked.' }
}

function Get-TavciLoopbackListenerSnapshot {
    param([Parameter(Mandatory = $true)][ValidateRange(1, 65535)][int]$Port)
    if (-not (Get-Command -Name Get-NetTCPConnection -ErrorAction SilentlyContinue)) {
        return [pscustomobject]@{ query_status = 'unknown'; port = $Port; listeners = @(); reason = 'Get-NetTCPConnection is unavailable.' }
    }
    try {
        $rows = @(Get-NetTCPConnection -State Listen -ErrorAction Stop | Where-Object { [int]$_.LocalPort -eq $Port })
    } catch {
        return [pscustomobject]@{ query_status = 'unknown'; port = $Port; listeners = @(); reason = $_.Exception.Message }
    }
    $listeners = @()
    foreach ($row in $rows) {
        $pidValue = $null
        try { $candidatePid = [int]$row.OwningProcess; if ($candidatePid -gt 0) { $pidValue = $candidatePid } } catch { }
        $path = $null; $commandLine = $null; $createTime = $null
        if ($pidValue) {
            try {
                $process = Get-Process -Id $pidValue -ErrorAction Stop
                $path = [string]$process.Path
                $createTime = [double]([DateTimeOffset]$process.StartTime.ToUniversalTime()).ToUnixTimeMilliseconds() / 1000.0
            } catch { }
            try {
                $processRecord = Get-CimInstance -ClassName Win32_Process -Filter ("ProcessId = {0}" -f $pidValue) -ErrorAction Stop
                if ($processRecord) { $commandLine = [string]$processRecord.CommandLine; if ($processRecord.ExecutablePath) { $path = [string]$processRecord.ExecutablePath } }
            } catch { }
        }
        $listeners += [pscustomobject]@{ local_address = [string]$row.LocalAddress; local_port = [int]$row.LocalPort
            pid = $pidValue; executable_path = $path; command_line = $commandLine; process_create_time_epoch = $createTime }
    }
    return [pscustomobject]@{ query_status = 'available'; port = $Port; listeners = @($listeners); reason = $null }
}

function Resolve-TavciPortListenerDecision {
    param([Parameter(Mandatory = $true)]$Snapshot,
          [Nullable[int]]$ExpectedPid = $null,
          [Nullable[double]]$ExpectedCreateTime = $null)
    if ($Snapshot.query_status -ne 'available') { return [pscustomobject]@{ status = 'unknown'; reason = [string]$Snapshot.reason } }
    $listeners = @($Snapshot.listeners)
    if ($listeners.Count -eq 0) { return [pscustomobject]@{ status = 'free'; reason = 'No listening socket was reported.' } }
    if ($listeners.Count -ne 1) { return [pscustomobject]@{ status = 'ambiguous'; reason = 'Multiple listener records exist for the required port.' } }
    $listener = $listeners[0]
    if ([int]$listener.local_port -ne [int]$Snapshot.port) { return [pscustomobject]@{ status = 'port_mismatch'; reason = 'Listener record does not match the requested port.' } }
    if ($null -eq $listener.pid -or [int]$listener.pid -le 0) { return [pscustomobject]@{ status = 'occupied_unknown_owner'; reason = 'Listener PID is unavailable.' } }
    if ($null -eq $ExpectedPid) { return [pscustomobject]@{ status = 'occupied'; reason = 'The configured port already has a listener.' } }
    if ([int]$listener.pid -ne [int]$ExpectedPid) { return [pscustomobject]@{ status = 'different_process'; reason = ("Listener belongs to PID {0}, expected newly started PID {1}." -f $listener.pid, $ExpectedPid) } }
    if ([string]$listener.local_address -ne '127.0.0.1') { return [pscustomobject]@{ status = 'address_mismatch'; reason = ("New process listener is bound to {0}, expected 127.0.0.1." -f $listener.local_address) } }
    if ($null -eq $ExpectedCreateTime -or $null -eq $listener.process_create_time_epoch) { return [pscustomobject]@{ status = 'identity_unknown'; reason = 'Listener creation identity is unavailable.' } }
    if ([Math]::Abs([double]$listener.process_create_time_epoch - [double]$ExpectedCreateTime) -gt 2.0) {
        return [pscustomobject]@{ status = 'identity_mismatch'; reason = 'Listener PID creation time differs from the newly started process.' }
    }
    return [pscustomobject]@{ status = 'owned_by_expected_process'; reason = 'PID and process creation identity match.' }
}

function Get-TavciPortOwnerDescription {
    param([Parameter(Mandatory = $true)]$Snapshot,
          [Parameter(Mandatory = $true)][string]$ExpectedExecutable,
          [Parameter(Mandatory = $true)][string]$ExpectedModel,
          [Parameter(Mandatory = $true)][string]$ExpectedProjector,
          [Parameter(Mandatory = $true)][string]$ProjectRoot)
    if ($Snapshot.query_status -ne 'available') { return ("Listener ownership is unknown: {0}" -f $Snapshot.reason) }
    $descriptions = @()
    foreach ($listener in @($Snapshot.listeners)) {
        if (-not $listener.pid) { $descriptions += ("address {0}, PID unknown" -f $listener.local_address); continue }
        $ownership = 'externally managed or unrelated; project ownership unverified'
        $sameExecutable = $false
        if ($listener.executable_path -and (Test-Path -LiteralPath $ExpectedExecutable -PathType Leaf)) {
            try { $sameExecutable = ([IO.Path]::GetFullPath([string]$listener.executable_path)).Equals([IO.Path]::GetFullPath($ExpectedExecutable), [StringComparison]::OrdinalIgnoreCase) } catch { }
        }
        if ($sameExecutable) { $ownership = 'executable matches configured llama-server, but ownership remains unverified without a matching launch sidecar' }
        $matchingSidecar = $false
        $logDirectory = Join-Path $ProjectRoot 'results\llama_logs'
        if (Test-Path -LiteralPath $logDirectory -PathType Container) {
            foreach ($sidecarFile in (Get-ChildItem -LiteralPath $logDirectory -Filter '*.runtime.json' -File -ErrorAction SilentlyContinue)) {
                try {
                    $sidecar = Get-Content -LiteralPath $sidecarFile.FullName -Raw | ConvertFrom-Json
                    $sidecarExe = [string]$sidecar.executable_path
                    $sidecarTime = [double]$sidecar.process_create_time_epoch
                    if ($sidecar.schema_version -eq 3 -and [int]$sidecar.server_pid -eq [int]$listener.pid -and
                        $sidecar.host -eq '127.0.0.1' -and [int]$sidecar.port -eq [int]$Snapshot.port -and
                        $sidecar.launch_id -and $listener.process_create_time_epoch -and
                        [Math]::Abs($sidecarTime - [double]$listener.process_create_time_epoch) -le 2.0 -and
                        $listener.executable_path -and
                        [IO.Path]::GetFullPath($sidecarExe).Equals([IO.Path]::GetFullPath([string]$listener.executable_path), [StringComparison]::OrdinalIgnoreCase) -and
                        [IO.Path]::GetFullPath([string]$sidecar.model_path).Equals([IO.Path]::GetFullPath($ExpectedModel), [StringComparison]::OrdinalIgnoreCase) -and
                        [IO.Path]::GetFullPath([string]$sidecar.projector_path).Equals([IO.Path]::GetFullPath($ExpectedProjector), [StringComparison]::OrdinalIgnoreCase)) {
                        $matchingSidecar = $true; break
                    }
                } catch { }
            }
        }
        if ($matchingSidecar) { $ownership = 'appears project-owned: matching schema-3 sidecar, PID, creation time, executable, port, model and projector' }
        $descriptions += ("address {0}, PID {1}, executable {2}; {3}; command line: {4}" -f $listener.local_address, $listener.pid, $(if ($listener.executable_path) { $listener.executable_path } else { '(unavailable)' }), $ownership, $(if ($listener.command_line) { $listener.command_line } else { '(unavailable)' }))
    }
    if ($descriptions.Count -eq 0) { return 'Listener is present, but owner details are unavailable.' }
    return [string]::Join([Environment]::NewLine, [string[]]$descriptions)
}

function Assert-TavciPostStartListenerIdentity {
    param([Parameter(Mandatory = $true)]$Snapshot,
          [Parameter(Mandatory = $true)][int]$ExpectedPid,
          [Parameter(Mandatory = $true)][double]$ExpectedCreateTime)
    $decision = Resolve-TavciPortListenerDecision -Snapshot $Snapshot -ExpectedPid $ExpectedPid -ExpectedCreateTime $ExpectedCreateTime
    if ($decision.status -ne 'owned_by_expected_process') {
        throw ("Post-start listener identity check failed ({0}): {1}" -f $decision.status, $decision.reason)
    }
    return $decision
}
