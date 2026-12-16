<#
Re-run the element baseline (three-way tables of the xval runner and the element cases) and diff it against the
stored baseline.

    powershell -NoProfile -ExecutionPolicy Bypass -File tests\elements\rerun_baseline.ps1 [-Python <python.exe>]
        [-Engine <source tree>] [-Wrapper <capped.py>] [-Out <dir>] [-Plecs <XML-RPC URL> | -Plecs '']
        [-Strict] [-Update] [-SkipRoute] [-CsvOnly]

-Python: the interpreter with pwlsim importable (default: $env:PWLSIM_PYTHON, else python on PATH).  -Engine: run the
steps with that source tree's src\ first on PYTHONPATH (default: the importable pwlsim).  -Wrapper: a script run as
`<python> -B <wrapper> --gb 6 --min 40 -- <python> -B <step>` around every step (a memory / wall-time cap such as
capped.py; default: $env:PWLSIM_STEP_WRAPPER, else none).  Every step runs with BLAS threads 1, one at a time, each
started only when more than 1.5 GB of physical memory is free.

Tool locations (ngspice, SIMPLIS, the PLECS XML-RPC URL and PLECS_server.exe) come from pwlx.toolpaths: environment
variables, tools.local.json (template tools.local.example.json), PATH. -Plecs overrides the URL; a tool that is not
found is a named SKIP in the step logs, not a failure.

Run from a source tree whose C++ core is built (build.ps1).  Steps: xval runner per group (ngspice, SIMPLIS, PLECS), the
second engine route (Python backend, engine only), the element three-way table, the engine-only element tests, the
judge (tests.xval.crosscheck), the tables and the diff (tests.elements.baseline).

PLECS: a PLECS XML-RPC server already answering on the port is used and left running. If none answers,
PLECS_server.exe -e (headless) is started and the processes this script started are closed at the end.

Exit code: 0 no regression against tests/elements/baseline; 1 regression (see <Out>\DIFF.md); 2 a step failed / run
incomplete. -Strict: a failed verdict, an engine value that moved beyond the reference spread d_ref of its quantity, or a case that lost a reference tool counts as a regression. -Update: make this run the stored baseline.
#>
param(
    [string]$Python = "",
    [string]$Engine = "",
    [string]$Wrapper = "",
    [string]$Out = "",
    [string]$Plecs = "",
    [switch]$Strict,
    [switch]$CsvOnly,
    [switch]$Update,
    [switch]$SkipRoute
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
Set-Location -LiteralPath $root
$py = if ($Python) { $Python } elseif ($env:PWLSIM_PYTHON) { $env:PWLSIM_PYTHON } else { "python" }
if (-not $Wrapper -and $env:PWLSIM_STEP_WRAPPER) { $Wrapper = $env:PWLSIM_STEP_WRAPPER }
if ($Engine) {
    $src = Join-Path (Resolve-Path $Engine).Path "src"
    $env:PYTHONPATH = if ($env:PYTHONPATH) { "$src;$($env:PYTHONPATH)" } else { $src }
}
# tool locations: pwlx.toolpaths (environment, tools.local.json, PATH); empty when not configured
function Get-ToolPath([string]$call) {
    "$(& $py -B -c "from pwlx import toolpaths as t; print($call or '')")".Trim()
}
$plecsExe = Get-ToolPath "t.plecs_server()"
if (-not $PSBoundParameters.ContainsKey("Plecs")) { $Plecs = Get-ToolPath "t.plecs_rpc()" }
$env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"; $env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONIOENCODING = "utf-8"
if ($CsvOnly -and $Update) { throw "-Update needs the complete report" }
if (-not $Out) { $Out = Join-Path $root ("tmp\baseline-" + (Get-Date -Format "yyyyMMdd-HHmmss")) }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
New-Item -ItemType Directory -Force (Join-Path $Out "logs") | Out-Null
$steps = New-Object System.Collections.ArrayList

function Wait-Memory {
    for ($i = 0; $i -lt 240; $i++) {
        $free = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB
        if ($free -gt 1.5) { return }
        Start-Sleep -Seconds 30
    }
    throw "free physical memory stayed below 1.5 GB for 2 hours"
}

function Invoke-Step([string]$name, [string[]]$arguments, [string]$note = "") {
    Wait-Memory
    $log = Join-Path $Out ("logs\" + $name + ".log")
    $t0 = Get-Date
    Write-Host "[$((Get-Date).ToString('HH:mm:ss'))] $name"
    $argList = if ($Wrapper) { @("-B", $Wrapper, "--gb", "6", "--min", "40", "--", $py, "-B") + $arguments } else { @("-B") + $arguments }
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $root -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $log -RedirectStandardError ($log + ".err")
    $rc = $p.ExitCode
    $min = ((Get-Date) - $t0).TotalMinutes
    [void]$steps.Add([pscustomobject]@{ step = $name; rc = $rc; minutes = ("{0:N2}" -f $min); note = $note })
    Write-Host "    rc $rc, $("{0:N1}" -f $min) min"
    return $log
}

function Get-OutputDir([string]$log) {
    $line = Get-Content $log | Where-Object { $_ -like "output *" } | Select-Object -First 1
    if ($line) { return $line.Substring(7).Trim() } else { return $null }
}

# PLECS: use a running server, else start one headless and remember what was started.
$started = @()
if ($Plecs) {
    $port = ([uri]$Plecs).Port
    $listening = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
    if (-not $listening -and $plecsExe -and (Test-Path -LiteralPath $plecsExe)) {
        $srv = Start-Process -FilePath $plecsExe -ArgumentList "-e" -PassThru -WindowStyle Hidden
        for ($i = 0; $i -lt 60 -and -not $listening; $i++) {
            Start-Sleep -Seconds 2
            $listening = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue
        }
        $started = @($srv)
        $children = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($srv.Id) AND Name = 'PLECS.exe'"
        foreach ($child in $children) {
            $started += Get-Process -Id $child.ProcessId -ErrorAction SilentlyContinue
        }
        Write-Host "started PLECS server: pid $($srv.Id) listening $([bool]$listening)"
    }
}

$runDirs = @()
# The groups and which of them the second engine route covers come from the runner itself
# (run_all --list-groups), not from a list kept here.
$groupLines = & $py -B -m tests.xval.run_all --list-groups
$allGroups = @($groupLines | ForEach-Object { ($_ -split "\s+")[0] } | Where-Object { $_ })
$routeGroups = @($groupLines | Where-Object { $_ -match "\sroute$" } | ForEach-Object { ($_ -split "\s+")[0] })
if ($allGroups.Count -eq 0) { throw "tests.xval.run_all --list-groups returned no groups" }
try {
    # an empty URL (not configured, or -Plecs '') is passed as "--plecs=" so the tools do not fall back to the configuration
    $plecsArg = if ($Plecs) { @("--plecs", $Plecs) } else { @("--plecs=") }
    foreach ($g in $allGroups) {
        $log = Invoke-Step "xval-$g" (@("-m", "tests.xval.run_all", "--group", $g, "--label", "base-$g") + $plecsArg)
        $d = Get-OutputDir $log
        if ($d) { $runDirs += $d }
    }
    if (-not $SkipRoute) {
        foreach ($g in $routeGroups) {
            $log = Invoke-Step "route-$g" @("-m", "tests.xval.run_all", "--group", $g, "--label", "route-$g", "--engine-route", "python") "engine only, Python backend"
            $d = Get-OutputDir $log
            if ($d) { $runDirs += $d }
        }
    }
    if ($runDirs.Count -gt 0 -and (Test-Path (Join-Path $runDirs[0] "environment.csv"))) {
        Copy-Item (Join-Path $runDirs[0] "environment.csv") (Join-Path $Out "environment.csv")
    }
    Invoke-Step "threeway" (@("-m", "tests.elements.threeway", "--out", (Join-Path $Out "THREEWAY.csv")) + $plecsArg) "exit 1 = a case not passed" | Out-Null
    Invoke-Step "element-tests" @("-m", "tests.elements.test_elements") "engine-only closed forms" | Out-Null
    Invoke-Step "acceptance-test" @("-m", "tests.elements.test_acceptance") "the verdict function on hand-made cases" | Out-Null
    $judge = @("-m", "tests.xval.crosscheck") + $runDirs + @("--out", (Join-Path $Out "xval"))
    if (-not $CsvOnly) { $judge += @("--summary", (Join-Path $Out "xval\SUMMARY.md")) }
    Invoke-Step "judge" $judge | Out-Null
} finally {
    $steps | Export-Csv -NoTypeInformation -Encoding UTF8 (Join-Path $Out "steps.csv")
    foreach ($process in $started) {
        if (-not $process.HasExited) { Stop-Process -Id $process.Id -ErrorAction SilentlyContinue }
    }
}

$extra = @("-m", "tests.elements.baseline", "--run", $Out)
if ($Strict) { $extra += "--strict" }
if ($CsvOnly) { $extra += "--csv-only" }
if ($Update) { $extra += "--update" }
Wait-Memory
if ($Wrapper) { & $py -B $Wrapper --gb 6 --min 40 -- $py -B @extra } else { & $py -B @extra }
$rc = $LASTEXITCODE
Write-Host "exit $rc ($Out)"
exit $rc
