<#
.SYNOPSIS
    Lädt das Open-Weight-Basismodell für größere NVIDIA-GPUs (Standard: Qwen/Qwen2.5-7B-Instruct, ~15 GB)
    wiederaufnahmefähig nach .\models\Qwen2.5-7B-Instruct herunter.
#>
param(
    [string]$Model = "Qwen/Qwen2.5-7B-Instruct",
    [string]$OutputDir = ""
)

$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtuelle Umgebung nicht gefunden. Bitte zuerst .\scripts\setup_windows.ps1 ausführen."
}

$argsList = @("-m", "skynet.cli", "download", "--model", $Model)
if ($OutputDir) {
    $argsList += @("--output", $OutputDir)
}

Write-Host "=== Lade Basismodell: $Model ==="
& $VenvPython @argsList
Write-Host "`nFertig. Starte Training mit: .\scripts\train_round.ps1"
