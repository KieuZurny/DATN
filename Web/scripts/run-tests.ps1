<#
.SYNOPSIS
    Run all OFDM, CNN and Web backend tests in an isolated temporary directory.
#>
param([switch]$Detailed)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$RepoRoot = Split-Path -Parent (Split-Path -Parent $ScriptDir)
$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { "python" }
$TestSessionName = (Get-Date -Format "yyyyMMdd-HHmmss") + "-" + [guid]::NewGuid().ToString("N")
$TestSession = [IO.Path]::GetFullPath((Join-Path $RepoRoot (".tmp\test-suite\" + $TestSessionName)))
$WorkspacePrefix = [IO.Path]::GetFullPath($RepoRoot).TrimEnd('\') + '\'
if (-not $TestSession.StartsWith($WorkspacePrefix, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Test temporary directory must remain inside the workspace."
}
New-Item -ItemType Directory -Path $TestSession -Force | Out-Null
$TestEnvNames = @('PYTHONPATH', 'PYTHONDONTWRITEBYTECODE', 'MPLCONFIGDIR', 'OFDM_WEB_RUNS_DIR')
$PreviousTestEnv = @{}
foreach ($TestEnvName in $TestEnvNames) {
    $PreviousTestEnv[$TestEnvName] = [Environment]::GetEnvironmentVariable($TestEnvName, 'Process')
}
$TestExitCode = 1
Push-Location -LiteralPath $RepoRoot
try {
    $env:PYTHONPATH = "$RepoRoot"
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:MPLCONFIGDIR = Join-Path $TestSession 'matplotlib'
    $env:OFDM_WEB_RUNS_DIR = Join-Path $TestSession 'web-runs'
    $TestArgs = @('-m', 'pytest', 'Test', 'Cnn/tests', 'Web/backend/tests', '-p', 'no:anyio',
        '-o', ("cache_dir=" + (Join-Path $TestSession 'cache')),
        ('--basetemp=' + (Join-Path $TestSession 'pytest-temp')))
    if ($Detailed) { $TestArgs += '-v' } else { $TestArgs += '-q' }
    Write-Host 'Running OFDM + CNN + Web backend tests.' -ForegroundColor Cyan
    Write-Host ("Isolated test files: " + $TestSession)
    & $PythonExe @TestArgs
    $TestExitCode = $LASTEXITCODE
    if ($TestExitCode -eq 0) {
        Write-Host 'All OFDM, CNN and Web backend tests passed.' -ForegroundColor Green
    }
} finally {
    Pop-Location
    foreach ($TestEnvName in $TestEnvNames) {
        [Environment]::SetEnvironmentVariable($TestEnvName, $PreviousTestEnv[$TestEnvName], 'Process')
    }
}
exit $TestExitCode
