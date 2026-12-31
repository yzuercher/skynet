<#
.SYNOPSIS
    Führt eine vollständige Positivitäts-Trainingsrunde aus (Standard: Qwen/Qwen2.5-7B-Instruct in bf16):
    1) Validiert Trainingsdaten (Anti-Bloat / Anti-Sycophancy / Windows-MCP-Schema)
    2) Lädt das Basismodell bei Bedarf automatisch nach .\models\ herunter
    3) Trainiert per korrektivem Token-Span-SFT + LoRA
    4) Mergt Adapter verlustfrei zurück in die Basisgewichte (0 Parameter-Bloat)
    5) Bewertet das gemergte Modell objektiv auf data/eval_windows_mcp.jsonl
#>
param(
    [string]$Config = "configs/qwen25_7b_windows_rtx.yaml",
    [string]$EvalFile = "data/eval_windows_mcp.jsonl",
    [switch]$SkipEval
)

$ErrorActionPreference = "Stop"
$VenvPython = Join-Path $PSScriptRoot "..\.venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    throw "Virtuelle Umgebung nicht gefunden. Bitte zuerst .\scripts\setup_windows.ps1 ausführen."
}

Write-Host "=== Schritt 1: Datensatz-Validierung ==="
& $VenvPython -m skynet.cli validate data/seed_windows_mcp.jsonl --preview 2

$BaseModel = & $VenvPython -c "import yaml; print(yaml.safe_load(open('$Config'))['base_model'])"
$ShortName = ($BaseModel -split "/")[-1]
$LocalModelDir = Join-Path (Join-Path $PSScriptRoot "..\models") $ShortName
if (-not (Test-Path (Join-Path $BaseModel "config.json")) -and -not (Test-Path (Join-Path $LocalModelDir "config.json"))) {
    Write-Host "`n=== Schritt 2: Lade Basismodell ($BaseModel) nach $LocalModelDir ==="
    & $VenvPython -m skynet.cli download --model $BaseModel --output $LocalModelDir
}

Write-Host "`n=== Schritt 3: Positivitäts-Training + Zero-Bloat LoRA-Merge ==="
& $VenvPython -m skynet.cli train --config $Config

if (-not $SkipEval) {
    $MergedDir = & $VenvPython -c "import yaml; print(yaml.safe_load(open('$Config'))['merged_output_dir'])"
    Write-Host "`n=== Schritt 4: Objektive Evaluation ($MergedDir) ==="
    & $VenvPython -m skynet.cli eval --model $MergedDir --eval-file $EvalFile --report-out "$MergedDir/eval_report.json"
}
