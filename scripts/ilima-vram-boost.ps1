<#
.SYNOPSIS
    Reclaims dedicated GPU VRAM from safe-to-stop Windows background UI/overlay processes
    before running Ilima, then optionally restores them on exit.

.DESCRIPTION
    Does not touch GPU drivers or active apps/IDEs. Stops AMD Adrenalin UI/overlay helpers
    (RadeonSoftware, AMDRSSrcExt, AMDRSServ) and Windows Widgets/shell hosts, measures the
    VRAM reclaimed, and (unless -ReclaimOnly is set) launches `ilima.exe start --config <Config>`
    inside a try/finally block that relaunches RadeonSoftware on exit.

.PARAMETER Config
    Path to the Ilima cluster configuration file (default: "ilima.json").

.PARAMETER DryRun
    Preview matching processes and their dedicated VRAM usage without stopping anything.

.PARAMETER ReclaimOnly
    Stop the background processes, print reclaimed VRAM, and exit without starting Ilima.

.PARAMETER RestartExplorer
    Also restart explorer.exe to release accumulated taskbar/DWM GPU memory.

.PARAMETER NoRestore
    Do not relaunch RadeonSoftware when Ilima exits.

.EXAMPLE
    .\scripts\ilima-vram-boost.ps1 -DryRun
    .\scripts\ilima-vram-boost.ps1 -ReclaimOnly
    .\scripts\ilima-vram-boost.ps1 -Config ilima.json -RestartExplorer
#>
param(
    [string]$Config = "ilima.json",
    [switch]$DryRun,
    [switch]$ReclaimOnly,
    [switch]$RestartExplorer,
    [switch]$NoRestore
)

$ErrorActionPreference = 'Continue'

function Get-DedicatedVramByPid {
    $map = @{}
    $totalMb = 0.0
    try {
        $samples = (Get-Counter "\GPU Process Memory(*)\Dedicated Usage" -ErrorAction Stop).CounterSamples
        foreach ($s in $samples) {
            if ($s.InstanceName -match "pid_([0-9]+)_") {
                $procId = [int]$matches[1]
                $mb = $s.CookedValue / 1MB
                if (-not $map.ContainsKey($procId)) {
                    $map[$procId] = 0.0
                }
                $map[$procId] += $mb
                $totalMb += $mb
            }
        }
    } catch {
        Write-Warning "Could not query Windows GPU Process Memory counters: $_"
    }
    return @{ ByPid = $map; TotalMb = [Math]::Round($totalMb, 0) }
}

function Get-TargetProcesses {
    $targetNames = @(
        "RadeonSoftware",
        "AMDRSSrcExt",
        "AMDRSServ",
        "WidgetBoard",
        "StartMenuExperienceHost",
        "ShellExperienceHost"
    )

    $targets = New-Object System.Collections.Generic.List[object]
    $seenIds = New-Object System.Collections.Generic.HashSet[int]

    foreach ($name in $targetNames) {
        $procs = Get-Process -Name $name -ErrorAction SilentlyContinue
        foreach ($p in $procs) {
            if ($seenIds.Add($p.Id)) {
                $targets.Add($p)
            }
        }
    }

    # Include msedgewebview2 helper processes spawned by Windows Widgets
    try {
        $cimWebViews = Get-CimInstance Win32_Process -Filter "Name = 'msedgewebview2.exe'" -ErrorAction Stop
        foreach ($w in $cimWebViews) {
            if ($w.CommandLine -and ($w.CommandLine -match "Widgets|WidgetBoard")) {
                if ($seenIds.Add([int]$w.ProcessId)) {
                    $p = Get-Process -Id ([int]$w.ProcessId) -ErrorAction SilentlyContinue
                    if ($p) {
                        $targets.Add($p)
                    }
                }
            }
        }
    } catch {}

    return $targets
}

$before = Get-DedicatedVramByPid
$targets = Get-TargetProcesses

# Capture RadeonSoftware executable path before stopping so we can restore it on exit
$radeonExe = $null
$radeonProc = Get-Process -Name "RadeonSoftware" -ErrorAction SilentlyContinue | Select-Object -First 1
if ($radeonProc) {
    try {
        $radeonExe = $radeonProc.Path
    } catch {}
    if (-not $radeonExe) {
        try {
            $cimRadeon = Get-CimInstance Win32_Process -Filter "ProcessId = $($radeonProc.Id)" -ErrorAction Stop
            if ($cimRadeon) { $radeonExe = $cimRadeon.ExecutablePath }
        } catch {}
    }
}

Write-Host "Dedicated GPU VRAM currently in use: $($before.TotalMb) MB" -ForegroundColor Cyan

if ($targets.Count -eq 0) {
    Write-Host "No safe-to-stop background VRAM consumers found." -ForegroundColor Green
} else {
    $rows = foreach ($t in $targets) {
        $vramMb = if ($before.ByPid.ContainsKey($t.Id)) { [Math]::Round($before.ByPid[$t.Id], 0) } else { 0 }
        [PSCustomObject]@{
            Process     = $t.ProcessName
            PID         = $t.Id
            DedicatedMB = $vramMb
        }
    }
    $rows = $rows | Sort-Object -Property DedicatedMB -Descending
    Write-Host "`nTarget background processes:" -ForegroundColor Yellow
    $rows | Format-Table -AutoSize
}

if ($DryRun) {
    $potentialMb = 0
    foreach ($t in $targets) {
        if ($before.ByPid.ContainsKey($t.Id)) {
            $potentialMb += $before.ByPid[$t.Id]
        }
    }
    if ($RestartExplorer) {
        Write-Host "[DryRun] Would also restart explorer.exe." -ForegroundColor Yellow
    }
    Write-Host "[DryRun] Potential direct VRAM reclaim: ~$([Math]::Round($potentialMb, 0)) MB (no processes stopped)." -ForegroundColor Green
    exit 0
}

foreach ($t in $targets) {
    try {
        Stop-Process -Id $t.Id -Force -ErrorAction Stop
    } catch {
        Write-Warning "Could not stop $($t.ProcessName) (PID $($t.Id)): $_"
    }
}

if ($RestartExplorer) {
    Write-Host "Restarting explorer.exe..." -ForegroundColor Cyan
    Stop-Process -Name "explorer" -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 1
    if (-not (Get-Process -Name "explorer" -ErrorAction SilentlyContinue)) {
        Start-Process "explorer.exe"
    }
}

Start-Sleep -Milliseconds 1500
$after = Get-DedicatedVramByPid
$reclaimedMb = $before.TotalMb - $after.TotalMb
Write-Host "Dedicated GPU VRAM after cleanup: $($after.TotalMb) MB (Reclaimed ~${reclaimedMb} MB of dedicated VRAM)" -ForegroundColor Green

if ($ReclaimOnly) {
    exit 0
}

$ilimaExe = $null
foreach ($cand in @(".\target\release\ilima.exe", ".\ilima.exe")) {
    if (Test-Path $cand) {
        $ilimaExe = (Resolve-Path $cand).Path
        break
    }
}

if (-not $ilimaExe) {
    Write-Error "Could not find ilima.exe (checked .\target\release\ilima.exe and .\ilima.exe)."
    if ($radeonExe -and -not $NoRestore -and (Test-Path $radeonExe)) {
        Start-Process -FilePath $radeonExe | Out-Null
    }
    exit 1
}

try {
    Write-Host "`nStarting Ilima: $ilimaExe start --config $Config" -ForegroundColor Cyan
    & $ilimaExe start --config $Config
} finally {
    if (-not $NoRestore -and $radeonExe -and (Test-Path $radeonExe)) {
        if (-not (Get-Process -Name "RadeonSoftware" -ErrorAction SilentlyContinue)) {
            Write-Host "`nRestoring RadeonSoftware ($radeonExe)..." -ForegroundColor Cyan
            Start-Process -FilePath $radeonExe | Out-Null
        }
    }
}
