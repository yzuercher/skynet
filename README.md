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

- **Standard — 16–24+ GB VRAM (Windows-MCP + 4-Domänen-Horizon-Scanning):** `configs/qwen25_7b_horizon_rtx.yaml` (`Qwen/Qwen2.5-7B-Instruct`, reines `bf16`-LoRA → `bf16`-Merge)
- **Nur Windows-MCP (7B):** `configs/qwen25_7b_windows_rtx.yaml`
- **Alternative — 8–12 GB VRAM (3B):** `configs/qwen25_3b_windows_rtx.yaml` (`Qwen/Qwen2.5-3B-Instruct`, 4-bit QLoRA → `bf16`-Merge)

```powershell
.\scripts\train_round.ps1
```

Nach Abschluss liegen im Zielordner `outputs/round_01_qwen25_7b_horizon/merged/`:
- das eigenständige gemergte Modell (exakt gleiche Parameterzahl wie das Basismodell),
- `merge_report.json` (Nachweis `param_delta == 0` und exakter Speicher-Vergleich gegen `models/Qwen2.5-7B-Instruct`),
- `eval_mcp_report.json` & `eval_horizon_report.json` (objektive Metriken inkl. False-Alert-Rate, Evidenz-Grounding, Anti-Hype & Bloat-Ratio),
- `comparison_report.md`, `comparison_report.html` & `comparison_report.json` (direkter Fortschrittsvergleich **Originalmodell vs. neueste Version** inkl. Side-by-Side-Diffs und Runden-Verlauf; die Original-Baseline wird einmalig unter `outputs/baseline_<Modell>/` gecacht).

### 2b. Trainingsfortschritt jederzeit prüfen (Originalmodell vs. neueste Version)

```powershell
# Vergleicht automatisch Originalmodell (z. B. models\Qwen2.5-7B-Instruct) mit der
# neuesten Version in outputs\*\merged und öffnet das interaktive HTML-Dashboard im Browser:
.\scripts\compare_models.ps1 -OpenHtml

# Oder direkt über die CLI (mit beliebigen Modellpfaden oder bereits erzeugten JSON-Reports):
.\.venv\Scripts\skynet.exe compare
.\.venv\Scripts\skynet.exe compare --baseline models/Qwen2.5-7B-Instruct --candidate outputs/round_02_correction/merged
```

### 3. Horizon Scanning im Skynet Harness (4 Domänen: KI/Software, Märkte, Cybersecurity, Regulierung CH/EU)

```powershell
# 1. Horizon-Scan über konfigurierte RSS/HTTP-Quellen (erstellt Delta-Briefing + loggt Trajektorien)
.\.venv\Scripts\skynet.exe scan `
  --model outputs/round_01_qwen25_7b_horizon/merged `
  --sources configs/horizon_sources.yaml `
  --notify-mcp

# 2. Fehlerhafte Bewertungen, Hype oder falsche Tool-Calls positiv korrigieren (0 Strafgradient)
.\.venv\Scripts\skynet.exe correct `
  --trajectories data/trajectories `
  --output data/corrections.local.jsonl

# 3. Runde 2 trainieren (startet vom gemergten Modell aus Runde 1 + 25 % Replay-Anker)
.\scripts\train_round.ps1 -Config configs/round_02_correction.yaml
```

> **Wie der Horizon-Harness Halluzinationen & Hype verhindert:**
> - **Non-GUI-first Ingestion (`src/skynet/horizon/sources.py`):** Liest RSS/Atom/HTTP direkt (`configs/horizon_sources.yaml`), ohne langsames Browser-Klicken.
> - **Delta-Deduplizierung (`src/skynet/horizon/store.py`):** Meldet nur **neue Signale** oder **Reifegrad-Wechsel** (`weak_signal` → `emerging_trend`); bereits bekannte Meldungen & `noise` werden aus dem Briefing unterdrückt.
> - **Deterministischer Evidenz- & Anti-Hype-Verifier (`src/skynet/horizon/evidence.py`):** Prüft jedes `<horizon_signal>`-JSON auf wörtlichen Fakten-/Zahlen-/CVE-Beleg im `<source_document>`, erzwingt ein konkretes `counter_signal` und blockiert Hype-Vokabular (*„revolutionär“*, *„bahnbrechend“*, *„Game-Changer“*). Abgelehnte Entwürfe landen direkt im Trajektorien-Log für `skynet correct`.
> - **Kein Notification-Spam:** Windows-MCP `Notification` wird ausschließlich bei neuen/hochgestuften `alert`-Signalen ausgelöst.

> **Tipp für schnelle Inferenz:** Du kannst das gemergte Modell auch über einen lokalen OpenAI-kompatiblen Server (`llama-server`, `vLLM`, `LM Studio`) bereitstellen und per `--api-url http://127.0.0.1:8080/v1` an `skynet scan`, `skynet agent` oder `skynet eval-horizon` anbinden.

---

## CLI-Übersicht

| Befehl | Funktion |
|---|---|
| `skynet download --model Qwen/Qwen2.5-7B-Instruct` | Lädt das Open-Weight-Basismodell lokal nach `models/` herunter (mit Resume) |
| `skynet validate data/seed_windows_mcp.jsonl data/seed_horizon_scanning.jsonl` | Prüft Datensätze gegen Anti-Bloat, Anti-Hype, Evidenz-Grounding & 21 MCP-Schemas |
| `skynet train --config configs/qwen25_7b_horizon_rtx.yaml` | Führt Positivitäts-Training (+ automatischen Zero-Bloat-Merge) aus |
| `skynet merge --base-model ... --adapter ... --output ...` | Mergt LoRA-Adapter verlustfrei zurück und verifiziert `param_delta == 0` |
| `skynet scan --model ... --sources configs/horizon_sources.yaml` | Führt den Horizon-Scanning-Harness aus, erzeugt Delta-Briefing & loggt Korrekturfälle |
| `skynet agent --model ... --task "..."` | Führt das Modell gegen `Windows-MCP` (oder `--mock-mcp`) aus und protokolliert Schritte |
| `skynet correct --trajectories data/trajectories` | Interaktive Korrektur falscher Tokenreihen ohne Bestrafung |
| `skynet eval --model ... --eval-file data/eval_windows_mcp.jsonl` | Objektive Messung von Windows-MCP-Genauigkeit, Sycophancy-Rate & Bloat-Ratio |
| `skynet eval-horizon --model ... --eval-file data/eval_horizon_scanning.jsonl` | Objektive Horizon-Metriken: False-Alert-Rate, Evidenz-Grounding, Anti-Hype & Bloat |
| `skynet compare [--baseline ... --candidate ...]` | Vergleicht Originalmodell vs. neueste Version (Delta-Tabelle, Side-by-Side-Diffs, HTML/MD/JSON-Report & Runden-Verlauf) |

---

## Projektstruktur

```text
skynet/
├── configs/
│   ├── qwen25_7b_horizon_rtx.yaml  # Standard: 7B bf16 für Windows-MCP + Horizon Scanning
│   ├── qwen25_7b_windows_rtx.yaml  # 7B bf16 nur Windows-MCP
│   ├── qwen25_3b_windows_rtx.yaml  # 3B QLoRA (8–12 GB VRAM)
│   ├── round_02_correction.yaml    # Iterativer Korrektur-Loop mit Replay-Ankern
│   └── horizon_sources.yaml        # Kuratierte 4-Domänen-Quellenliste (CH/EU + Global)
├── data/
│   ├── seed_windows_mcp.jsonl      # 20 kuratierte Windows-MCP Positiv- & Korrektur-Beispiele
│   ├── seed_horizon_scanning.jsonl # 29 kuratierte 4-Domänen Horizon-Scanning-Beispiele
│   ├── eval_windows_mcp.jsonl      # 8 objektive Windows-MCP-Testfälle
│   ├── eval_horizon_scanning.jsonl # 10 objektive Horizon-Scanning-Testfälle
│   └── horizon_sample_feed.jsonl   # Offline-Testfeed für lokalen Harness-Dry-Run
├── scripts/
│   ├── setup_windows.ps1           # PowerShell-Setup + automatischer 7B-Download
│   ├── download_model.ps1          # Separater, wiederaufnahmefähiger Modell-Download
│   ├── train_round.ps1             # Validate -> Download -> Train -> Merge -> Dual-Eval -> Compare
│   └── compare_models.ps1          # Fortschrittsvergleich Originalmodell vs. neueste Version (+ HTML-Dashboard)
├── src/skynet/
│   ├── positivity/                 # Span-Masking, streng positiver Loss, Dataset, Trainer, Zero-Bloat-Merge
│   ├── horizon/                    # Horizon-Schemas, Evidenz-/Anti-Hype-Verifier, RSS-Ingestion, Delta-Store, Harness
│   ├── correction/                 # Anti-Sycophancy-/Anti-Bloat-Filter, JSONL-Store, Review-CLI
│   ├── mcp_bridge/                 # 21 CursorTouch/Windows-MCP-Schemas, Tool-Format, Stdio-/Mock-Client
│   ├── agent/                      # Lokaler Agent-Loop (Transformers / OpenAI-API) + Trajektorien-Log
│   ├── eval/                       # Objektive Windows-MCP- & Horizon-Scanning-Evaluationssuiten
│   └── cli.py                      # `skynet` CLI
└── tests/                          # Unit-Tests + Horizon-Harness-Tests + Offline-CPU-PyTorch-Smoke-Test
```
