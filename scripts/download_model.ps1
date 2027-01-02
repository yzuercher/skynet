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
$env:PYTHONUTF8 = "1"

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)][string]$Executable,
        [string[]]$Arguments = @()
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Executable @Arguments
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prevEap
    }
    if ($exitCode -ne 0) {
        throw "Befehl fehlgeschlagen (Exit-Code $exitCode): $Executable $($Arguments -join ' ')"
    }
}

$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtuelle Umgebung nicht gefunden. Bitte zuerst .\scripts\setup_windows.ps1 ausführen."
}

$argsList = @("-m", "skynet.cli", "download", "--model", $Model)
if ($OutputDir) {
    $argsList += @("--output", $OutputDir)
}

Write-Host "=== Lade Basismodell: $Model ==="
Invoke-Checked $VenvPython $argsList
Write-Host "`nFertig. Starte Training mit: .\scripts\train_round.ps1"
