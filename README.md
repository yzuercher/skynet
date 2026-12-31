# Skynet Positivity — Korrektives Token-Span-Training für Windows-MCP

Trainings- und Korrektur-Framework für kompakte Open-Weight-Sprachmodelle (z. B. `Qwen2.5-3B-Instruct` / `Qwen2.5-7B-Instruct`), die über [CursorTouch/Windows-MCP](https://github.com/CursorTouch/Windows-MCP) Windows 10/11 präzise, sachlich und ohne Aufblähen steuern.

> **Wichtige Einordnung zu `CursorTouch/Windows-MCP`:**  
> `Windows-MCP` ist kein neuronales Sprachmodell (es enthält keine Gewichte), sondern ein Python-MCP-Server mit 21 Windows-Automatisierungs-Tools (`App`, `FileSystem`, `PowerShell`, `Process`, `Registry`, `Clipboard`, `Snapshot`, `Screenshot`, `Click`, `Type`, `Scroll`, `Move`, `Shortcut`, `MultiSelect`, `MultiEdit`, `Wait`, `WaitFor`, `Scrape`, `Notification`, `DisplayInventory`, `ControlStatus`).  
> **Skynet Positivity** trainiert ein kompaktes Open-Weight-Basismodell gezielt auf genau diesen 21-Tool-Aktionsraum und koppelt es über MCP an deinen Windows-Desktop.

---

## Das Prinzip „Positivität“ (keine Bestrafung, kein Human-Pleasing, kein Aufblähen)

Klassisches Post-Training (RLHF, PPO, DPO) arbeitet mit Negativ-Rewards oder „Rejected“-Strafgradienten und menschlichen Gefälligkeits-Ratings. Das erzeugt typischerweise **Sycophancy („Human-Pleasing“)**, **Geschwätzigkeit (Output-Bloat)** und instabile Wahrscheinlichkeitsverschiebungen.

**Skynet Positivity** ersetzt Bestrafung durch vier harte technische Invarianten:

1. **Streng nicht-negatives Korrektur-Span-Training (`src/skynet/positivity/span_masking.py`, `loss.py`):**
   - Bei einer falschen oder aufgeblähten Modell-Ausgabe $\hat{y}$ wird **kein Negativ-Loss** berechnet.
   - Stattdessen wird $\hat{y}$ Token-für-Token mit der minimalen korrigierten Ziel-Tokenreihe $y^*$ abgeglichen:
     - **Prompt-Tokens:** Gewicht $w_i = 0{,}0$ (maskiert).
     - **Korrigierte / ersetzte / eingefügte Tokens in $y^*$:** volles positives Gewicht $w_i = 1{,}0$.
     - **Deletion-Boundary-Boost:** Wurden im Entwurf Floskeln am Anfang oder Ende entfernt, erhält der unmittelbar folgende Ziel-Token (z. B. `<tool_call>` bzw. `<eos>`) positives Gewicht $w_i = 1{,}0$ — das Modell lernt direktes Handeln und rechtzeitiges Stoppen mit **0 Strafgradienten**.
     - **Bereits korrekte Anker-Tokens:** kleines positives Ankergewicht $w_i = 0{,}15$ gegen Vergessen (Catastrophic Forgetting).
   - Die Verlustfunktion erzwingt zur Laufzeit $w_i \ge 0$ für jeden Token:
     $$\mathcal{L}_{\text{pos}}(\theta) = \frac{\sum_i w_i \cdot \bigl(-\log p_\theta(t_i^* \mid x, t_{<i}^*)\bigr)}{\sum_i w_i + \epsilon}$$

2. **Anti-Human-Pleasing- & Anti-Bloat-Filter (`src/skynet/correction/filters.py`):**
   - Blockiert Trainingsbeispiele mit deutschen/englischen Höflichkeits- oder Schmeichelfloskeln (*„Gerne!“*, *„Du hast völlig recht!“*, *„Of course! I'd be happy to help“*, *„Sag mir gerne Bescheid…“*).
   - Erzwingt reine `<tool_call>...</tool_call>`-Ausgaben ohne begleitende Prosa bei Tool-Turns.
   - Prüft jeden Tool-Aufruf strikt gegen die 21 echten `CursorTouch/Windows-MCP`-Schemas (`src/skynet/mcp_bridge/schemas.py`).
   - Begrenzt Ziel-Tokenlängen und verhindert unnötiges Aufblähen gegenüber dem Entwurf.

3. **Null Parameter-Bloat durch LoRA-Merge (`src/skynet/positivity/merge.py`):**
   - Training nutzt einen kompakten LoRA-Adapter (`r=16`, kein Stapeln mehrerer Adapter, keine Zusatz-Layer).
   - Direkt nach jeder Trainingsrunde faltet `skynet merge` den Adapter verlustfrei (`merge_and_unload`) zurück in die Basisgewichte ($W' = W + \frac{\alpha}{r} B A$) und erzwingt **`param_delta == 0`** (exakt gleiche Parameteranzahl wie das Ausgangsmodell).

4. **Objektive Evaluation statt Gefälligkeit (`src/skynet/eval/metrics.py`):**
   - Misst ausschließlich `schema_validity_rate`, `tool_name_accuracy`, `args_match_accuracy`, `sycophancy_rate` (Ziel: `0.0`), `narration_leak_rate` (Ziel: `0.0`) und `mean_bloat_ratio` (Ziel: `<= 1.15`).

---

## Schnellstart (Windows 10/11 mit NVIDIA-GPU + Windows-MCP)

### 1. Einrichtung & Modell-Download (`Qwen/Qwen2.5-7B-Instruct`, ~15 GB)

```powershell
# Repository klonen, Abhängigkeiten installieren & Qwen/Qwen2.5-7B-Instruct nach .\models\ laden
.\scripts\setup_windows.ps1 -InstallWindowsMcp
```

Das installiert PyTorch (CUDA), `transformers`, `peft`, `bitsandbytes`, `huggingface-hub`, das offizielle `mcp`-SDK, validiert `data/seed_windows_mcp.jsonl` und lädt **`Qwen/Qwen2.5-7B-Instruct`** wiederaufnahmefähig nach `models\Qwen2.5-7B-Instruct\` herunter.  
Separater Download jederzeit möglich über `.\scripts\download_model.ps1` oder `skynet download`.

### 2. Runde 1 trainieren, verlustfrei mergen & objektiv bewerten

- **Standard — 16–24+ GB VRAM (z. B. RTX 3090 / 4080 / 4090 / 5080 / 5090):** `configs/qwen25_7b_windows_rtx.yaml` (`Qwen/Qwen2.5-7B-Instruct`, reines `bf16`-LoRA → `bf16`-Merge)
- **Alternative — 8–12 GB VRAM (z. B. RTX 3060 / 4060 / 4070):** `configs/qwen25_3b_windows_rtx.yaml` (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA → `bf16`-Merge)

```powershell
.\scripts\train_round.ps1
```

Nach Abschluss liegen im Zielordner `outputs/round_01_qwen25_7b/merged/`:
- das eigenständige gemergte Modell (exakt gleiche Parameterzahl wie das Basismodell),
- `merge_report.json` (Nachweis `param_delta == 0` und exakter Speicher-Vergleich gegen `models/Qwen2.5-7B-Instruct`),
- `eval_report.json` (objektive Metriken auf `data/eval_windows_mcp.jsonl`).

### 3. Live-Betrieb mit `CursorTouch/Windows-MCP` & iterativer Korrektur-Loop

```powershell
# 1. Agent gegen lokalen Windows-MCP-Server laufen lassen (zeichnet Trajektorien auf)
.\.venv\Scripts\skynet.exe agent `
  --model outputs/round_01_qwen25_7b/merged `
  --task "Liste die 5 Prozesse mit höchster RAM-Nutzung."

# 2. Fehlerhafte oder geschwätzige Schritte positiv korrigieren (zeigt Span-Diff mit 0 Strafgradient)
.\.venv\Scripts\skynet.exe correct `
  --trajectories data/trajectories `
  --output data/corrections.local.jsonl

# 3. Runde 2 trainieren (startet vom gemergten Modell aus Runde 1 + 25 % Replay-Anker)
.\scripts\train_round.ps1 -Config configs/round_02_correction.yaml
```

> **Tipp für schnelle Inferenz:** Du kannst das gemergte Modell auch über einen lokalen OpenAI-kompatiblen Server (`llama-server`, `vLLM`, `LM Studio`) bereitstellen und per `--api-url http://127.0.0.1:8080/v1` an `skynet agent` oder `skynet eval` anbinden.

---

## CLI-Übersicht

| Befehl | Funktion |
|---|---|
| `skynet download --model Qwen/Qwen2.5-7B-Instruct` | Lädt das Open-Weight-Basismodell lokal nach `models/` herunter (mit Resume) |
| `skynet validate data/seed_windows_mcp.jsonl --preview 3` | Prüft Datensätze gegen Anti-Bloat & alle 21 Windows-MCP-Schemas + zeigt Span-Diffs |
| `skynet train --config configs/qwen25_7b_windows_rtx.yaml` | Führt Positivitäts-Training (+ automatischen Zero-Bloat-Merge) aus |
| `skynet merge --base-model ... --adapter ... --output ...` | Mergt LoRA-Adapter verlustfrei zurück und verifiziert `param_delta == 0` |
| `skynet agent --model ... --task "..."` | Führt das Modell gegen `Windows-MCP` (oder `--mock-mcp`) aus und protokolliert Schritte |
| `skynet correct --trajectories data/trajectories` | Interaktive Korrektur falscher Tokenreihen ohne Bestrafung |
| `skynet eval --model ... --eval-file data/eval_windows_mcp.jsonl` | Objektive Messung von Tool-Genauigkeit, Sycophancy-Rate und Bloat-Ratio |

---

## Projektstruktur

```text
skynet/
├── configs/                    # GPU-Konfigurationen (3B, 7B, Round 2+ Korrektur-Loop)
├── data/
│   ├── seed_windows_mcp.jsonl  # 20 kuratierte Positiv- & Korrektur-Beispiele (DE/EN)
│   └── eval_windows_mcp.jsonl  # 8 objektive Held-out-Testfälle
├── scripts/
│   ├── setup_windows.ps1       # PowerShell-Setup für Windows + NVIDIA CUDA
│   └── train_round.ps1         # Ein-Befehl-Pipeline: Validate -> Train -> Merge -> Eval
├── src/skynet/
│   ├── positivity/             # Span-Masking, streng positiver Loss, Dataset, Trainer, Zero-Bloat-Merge
│   ├── correction/             # Anti-Sycophancy-/Anti-Bloat-Filter, JSONL-Store, Review-CLI
│   ├── mcp_bridge/             # 21 CursorTouch/Windows-MCP-Schemas, Tool-Format, Stdio-/Mock-Client
│   ├── agent/                  # Lokaler Agent-Loop (Transformers / OpenAI-API) + Trajektorien-Log
│   ├── eval/                   # Objektive Anti-Bloat- & Tool-Accuracy-Metriken
│   └── cli.py                  # `skynet` CLI
└── tests/                      # Unit-Tests + Offline-CPU-PyTorch/PEFT-Training- & Merge-Smoke-Test
```
