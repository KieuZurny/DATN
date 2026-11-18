<#
.SYNOPSIS
    Khởi động máy chủ phát triển Vite frontend của OFDM & CNN Lab tại cổng 5173.
    Có thể gọi từ thư mục gốc repository hoặc từ trong thư mục Web/.
#>
param(
    [int]$Port = 5173
)

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$WebDir = Split-Path -Parent $ScriptDir
$FrontendDir = Join-Path $WebDir "frontend"

Write-Host "[OFDM & CNN Lab] Starting Vite frontend dev server on http://127.0.0.1:${Port} ..." -ForegroundColor Cyan
Write-Host "[OFDM & CNN Lab] FrontendDir : $FrontendDir"

Push-Location -LiteralPath $FrontendDir
try {
    & npm.cmd run dev -- --port $Port
} finally {
    Pop-Location
}
