<#
.SYNOPSIS
    Führt eine vollständige Positivitäts-Trainingsrunde aus:
    1) Validiert Trainingsdaten (Anti-Bloat / Anti-Sycophancy / Windows-MCP-Schema)
    2) Trainiert per korrektivem Token-Span-SFT + LoRA
    3) Mergt Adapter verlustfrei zurück in die Basisgewichte (0 Parameter-Bloat)
    4) Bewertet das gemergte Modell objektiv auf data/eval_windows_mcp.jsonl
#>
param(
    [string]$Config = "configs/qwen25_3b_windows_rtx.yaml",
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

Write-Host "`n=== Schritt 2: Positivitäts-Training + Zero-Bloat LoRA-Merge ==="
& $VenvPython -m skynet.cli train --config $Config

if (-not $SkipEval) {
    $MergedDir = & $VenvPython -c "import yaml; print(yaml.safe_load(open('$Config'))['merged_output_dir'])"
    Write-Host "`n=== Schritt 3: Objektive Evaluation ($MergedDir) ==="
    & $VenvPython -m skynet.cli eval --model $MergedDir --eval-file $EvalFile --report-out "$MergedDir/eval_report.json"
}
