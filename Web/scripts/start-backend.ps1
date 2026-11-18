<#
.SYNOPSIS
    Khởi động máy chủ FastAPI backend của OFDM & CNN Lab tại cổng 8000.
    Có thể gọi từ thư mục gốc repository hoặc từ trong thư mục Web/.
#>
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [switch]$Reload
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$WebDir = Split-Path -Parent $ScriptDir
$RepoRoot = Split-Path -Parent $WebDir

$VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (Test-Path -LiteralPath $VenvPython) {
    $PythonExe = $VenvPython
} else {
    $PythonExe = "python"
}

$env:PYTHONPATH = "$RepoRoot"
$env:MPLCONFIGDIR = Join-Path $RepoRoot ".tmp\matplotlib"

Write-Host "[OFDM & CNN Lab] Starting FastAPI backend on http://${BindHost}:${Port} ..." -ForegroundColor Cyan
Write-Host "[OFDM & CNN Lab] RepoRoot   : $RepoRoot"
Write-Host "[OFDM & CNN Lab] PythonExe  : $PythonExe"

Push-Location -LiteralPath $RepoRoot
try {
    if ($Reload) {
        & $PythonExe -m uvicorn Web.backend.main:app --host $BindHost --port $Port --reload
    } else {
        & $PythonExe -m uvicorn Web.backend.main:app --host $BindHost --port $Port
    }
} finally {
    Pop-Location
}
