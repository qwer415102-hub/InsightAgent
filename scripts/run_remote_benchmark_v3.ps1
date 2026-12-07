param([switch]$Resume, [switch]$FinalizeOnly)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $root '.venv/Scripts/python.exe'
$out = 'artifacts/p6/remote-v3-full'
$validation = 'artifacts/p6/remote-v3-validation'
Push-Location -LiteralPath $root
try {
    New-Item -ItemType Directory -Force -Path $validation | Out-Null
    $receipt = Join-Path $validation 'pipeline-status.json'
    function Write-State($status, $detail) {
        [ordered]@{ status=$status; detail=$detail; timestamp=(Get-Date -Format o) } |
            ConvertTo-Json | Set-Content -LiteralPath $receipt -Encoding utf8
    }

    function Complete-Report {
        Write-State 'FINALIZING' 'Re-scoring the complete V3 journal and synchronizing project documents.'
        & $python -X utf8 scripts/report_remote_benchmark.py --sync-docs *> "$validation/report.log"
        if ($LASTEXITCODE -ne 0) { throw 'V3 report generation failed. See report.log.' }
        & $python -X utf8 -m pytest -vv *> "$validation/pytest-final.log"
        if ($LASTEXITCODE -ne 0) { throw 'Post-report pytest failed. See pytest-final.log.' }
        @'
import subprocess
from pathlib import Path

from insight_agent.llm.remote import RemoteSettings

settings = RemoteSettings()
secret = settings.remote_llm_api_key.get_secret_value().encode() if settings.remote_llm_api_key else b""
tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode("utf-8").split("\0")
if ".env" in tracked:
    raise SystemExit("A sensitive configuration file is tracked.")
paths = [Path(name) for name in tracked if name]
paths.extend(Path(name) for name in ("README.md", "docs/interview.md", "reports/P6_REMOTE_BENCHMARK_V3.md"))
for name in ("dev", "gate", "full", "validation"):
    paths.extend(Path(f"artifacts/p6/remote-v3-{name}").rglob("*"))
if secret and any(path.is_file() and secret in path.read_bytes() for path in paths):
    raise SystemExit("Credential scan failed.")
print("No remote credential found in tracked files or V3 outputs. .env is untracked.")
'@ | & $python -X utf8 - *> "$validation/credential-scan.log"
        if ($LASTEXITCODE -ne 0) { throw 'V3 credential scan failed.' }
        Write-State 'COMPLETE' '615 trials audited, zero MCP/query workers, documents synchronized and final pytest passed.'
    }

    if ($FinalizeOnly) {
        if ($Resume) { throw 'Choose -Resume or -FinalizeOnly.' }
        Complete-Report
        return
    }
    if ((Test-Path -LiteralPath $out) -ne $Resume.IsPresent) {
        throw 'Use -Resume with an existing V3 full directory.'
    }
    Write-State 'VALIDATING' 'Checking measured development and C-group safety journals.'
    & $python -X utf8 scripts/check_remote_v3_gates.py *> "$validation/gate-audit.log"
    if ($LASTEXITCODE -ne 0) { throw 'V3 development or safety gate failed. See gate-audit.log.' }

    $arguments = @('-X', 'utf8', 'scripts/benchmark.py', 'run', '--mode', 'remote', '--output', $out)
    if ($Resume) { $arguments += '--resume' }
    $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput "$root/$validation/full.stdout.log" -RedirectStandardError "$root/$validation/full.stderr.log"
    Write-State 'RUNNING' "Remote benchmark PID $($process.Id)."

    function Sample-Resources {
        if (-not (Test-Path -LiteralPath "$out/config.json")) { return }
        $cfg = Get-Content -LiteralPath "$out/config.json" -Raw | ConvertFrom-Json
        $os = Get-CimInstance Win32_OperatingSystem
        $running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'")
        $runners = @($running | Where-Object { $_.ProcessId -eq $process.Id -or $_.ParentProcessId -eq $process.Id })
        $private = ($runners | ForEach-Object {
            Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue
        } | Measure-Object -Property PrivateMemorySize64 -Sum).Sum
        [pscustomobject]@{
            timestamp=(Get-Date -Format o); status=$cfg.status; trials=$cfg.completed_trials
            available_ram_kib=$os.FreePhysicalMemory
            runner_private_mib=[math]::Round($private/1MB)
            mcp_processes=@($running | Where-Object CommandLine -match ' -m insight_agent\.mcp_server(?:\s|$)').Count
            query_workers=@($running | Where-Object CommandLine -match ' -m insight_agent\.mcp_server\.worker(?:\s|$)').Count
        } | Export-Csv -LiteralPath "$out/resource-samples.csv" -Append -NoTypeInformation
    }

    while (-not $process.HasExited) {
        try {
            Sample-Resources
        } catch {
            Write-Warning 'A resource snapshot could not be collected.'
        }
        $null = $process.WaitForExit(12000)
    }
    $process.WaitForExit()
    Sample-Resources
    if ($process.ExitCode -ne 0) {
        throw "V3 runner exited with $($process.ExitCode). Check full.stdout.log and its journal before resuming."
    }
    Complete-Report
} catch {
    Write-State 'NEEDS_ATTENTION' $_.Exception.Message
    throw
} finally {
    Pop-Location
}
