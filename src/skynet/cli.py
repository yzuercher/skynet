"""Command-line interface for Skynet Positivity."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import asdict
from pathlib import Path

from skynet.config import AntiBloatFilterConfig, PositivityLossConfig, load_training_config
from skynet.correction.workflow import run_interactive_review
from skynet.positivity.dataset import filter_and_mix_records
from skynet.positivity.span_masking import format_span_diff_preview


def _cmd_validate(args: argparse.Namespace) -> int:
    filter_cfg = AntiBloatFilterConfig()
    loss_cfg = PositivityLossConfig()
    records, report = filter_and_mix_records(args.files, filter_config=filter_cfg)
    print(
        f"Geladen: {report.total_loaded} | Akzeptiert: {report.accepted} | "
        f"Abgelehnt: {report.rejected} | Korrektiv: {report.corrective_examples} | "
        f"Rein positiv: {report.pure_positive_examples}"
    )
    if report.rejection_samples:
        print("\nAbgelehnte Einträge:")
        for rec_id, reasons in report.rejection_samples:
            print(f"  - {rec_id}: {'; '.join(reasons)}")

    if args.preview > 0:
        print(f"\nPositivitäts-Span-Vorschau (erste {min(args.preview, len(records))}):")
        for rec in records[: args.preview]:
            print(f"\n[{rec.id}] source={rec.source} corrective={rec.draft is not None}")
            print("  " + format_span_diff_preview(rec.draft, rec.target, config=loss_cfg))

    return 0 if report.rejected == 0 else 1


def _cmd_train(args: argparse.Namespace) -> int:
    from skynet.positivity.trainer import train_positivity_model

    cfg = load_training_config(args.config)
    if args.no_merge:
        cfg = cfg.model_copy(update={"merge_after_train": False})
    report = train_positivity_model(cfg)
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


def _cmd_merge(args: argparse.Namespace) -> int:
    from skynet.positivity.merge import merge_lora_without_bloat

    report = merge_lora_without_bloat(
        base_model=args.base_model,
        adapter_path=args.adapter,
        output_dir=args.output,
        precision=args.precision,
        max_disk_growth_ratio=args.max_disk_growth_ratio,
    )
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


def _cmd_correct(args: argparse.Namespace) -> int:
    saved = run_interactive_review(
        trajectory_source=args.trajectories,
        output_path=args.output,
    )
    print(f"\nFertig: {saved} positive/korrektive Einträge in {args.output} gespeichert.")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    from skynet.agent.loop import OpenAICompatibleBackend, TransformersBackend
    from skynet.eval.metrics import evaluate_predictions, load_eval_cases

    cases = load_eval_cases(args.eval_file)
    if args.api_url:
        backend = OpenAICompatibleBackend(
            base_url=args.api_url,
            model_name=args.model,
        )
    else:
        backend = TransformersBackend(model_path=args.model, precision=args.precision)

    predictions = [backend.generate(case.messages, max_new_tokens=args.max_new_tokens) for case in cases]
    report = evaluate_predictions(cases, predictions)
    summary = {
        "total_cases": report.total_cases,
        "tool_cases": report.tool_cases,
        "schema_validity_rate": round(report.schema_validity_rate, 4),
        "tool_name_accuracy": round(report.tool_name_accuracy, 4),
        "args_match_accuracy": round(report.args_match_accuracy, 4),
        "sycophancy_rate": round(report.sycophancy_rate, 4),
        "narration_leak_rate": round(report.narration_leak_rate, 4),
        "mean_bloat_ratio": round(report.mean_bloat_ratio, 4),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.report_out:
        Path(args.report_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_out).write_text(
            json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


def _cmd_agent(args: argparse.Namespace) -> int:
    from skynet.agent.loop import OpenAICompatibleBackend, TransformersBackend, run_agent_episode
    from skynet.mcp_bridge.client import MockWindowsMCPClient, StdioWindowsMCPClient

    if args.api_url:
        backend = OpenAICompatibleBackend(base_url=args.api_url, model_name=args.model)
    else:
        backend = TransformersBackend(model_path=args.model, precision=args.precision)

    async def _run() -> None:
        if args.mock_mcp:
            client = MockWindowsMCPClient()
            traj = await run_agent_episode(
                args.task,
                backend,
                client,
                max_steps=args.max_steps,
                trajectory_log_path=args.log_path,
            )
        else:
            mcp_args = args.mcp_args.split() if args.mcp_args else ["windows-mcp", "serve"]
            async with StdioWindowsMCPClient(command=args.mcp_command, args=mcp_args) as client:
                traj = await run_agent_episode(
                    args.task,
                    backend,
                    client,
                    max_steps=args.max_steps,
                    trajectory_log_path=args.log_path,
                )
        print(f"Run {traj.run_id} abgeschlossen ({len(traj.steps)} Schritte, succeeded={traj.succeeded}).")
        if traj.steps:
            print(f"Letzter Output:\n{traj.steps[-1].model_output}")
        print(f"Trajektorie protokolliert unter: {args.log_path}")

    asyncio.run(_run())
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    model_id: str = args.model
    out_dir = Path(args.output) if args.output else Path("models") / model_id.split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Lade {model_id} nach {out_dir} ...")
    saved_path = snapshot_download(
        repo_id=model_id,
        local_dir=str(out_dir),
    )
    print(f"Download abgeschlossen: {saved_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skynet",
        description="Skynet Positivity: Korrektives Token-Span-Training für Windows-MCP ohne Bestrafung & Bloat.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Basismodell (Standard: Qwen/Qwen2.5-7B-Instruct) lokal herunterladen.")
    p_dl.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HuggingFace-Modell-ID.")
    p_dl.add_argument("--output", default=None, help="Zielordner (Standard: models/<Modellname>).")
    p_dl.set_defaults(func=_cmd_download)

    p_val = sub.add_parser("validate", help="Datensätze mit Anti-Bloat & Windows-MCP-Schema prüfen.")
    p_val.add_argument("files", nargs="+", help="JSONL-Trainingsdateien.")
    p_val.add_argument("--preview", type=int, default=3, help="Anzahl Span-Diff-Vorschauen.")
    p_val.set_defaults(func=_cmd_validate)

    p_train = sub.add_parser("train", help="Positivitäts-Korrektur-Training (+ optional LoRA-Merge) starten.")
    p_train.add_argument("--config", required=True, help="Pfad zur YAML-Trainingskonfiguration.")
    p_train.add_argument("--no-merge", action="store_true", help="LoRA-Merge nach dem Training überspringen.")
    p_train.set_defaults(func=_cmd_train)

    p_merge = sub.add_parser("merge", help="LoRA-Adapter verlustfrei & ohne Parameter-Bloat ins Basismodell mergen.")
    p_merge.add_argument("--base-model", required=True, help="Basismodell (HF-Name oder lokaler Pfad).")
    p_merge.add_argument("--adapter", required=True, help="Pfad zum trainierten LoRA-Adapter.")
    p_merge.add_argument("--output", required=True, help="Zielverzeichnis für gemergtes Modell.")
    p_merge.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_merge.add_argument("--max-disk-growth-ratio", type=float, default=1.05)
    p_merge.set_defaults(func=_cmd_merge)

    p_corr = sub.add_parser("correct", help="Aufgezeichnete Windows-MCP-Trajektorien interaktiv korrigieren.")
    p_corr.add_argument("--trajectories", default="data/trajectories", help="JSONL-Datei oder Ordner.")
    p_corr.add_argument("--output", default="data/corrections.local.jsonl", help="Ziel-JSONL für Korrekturen.")
    p_corr.set_defaults(func=_cmd_correct)

    p_eval = sub.add_parser("eval", help="Modell objektiv auf Tool-Genauigkeit, Anti-Sycophancy & Bloat prüfen.")
    p_eval.add_argument("--model", required=True, help="Lokaler Checkpoint-Pfad oder Modellname.")
    p_eval.add_argument("--eval-file", default="data/eval_windows_mcp.jsonl")
    p_eval.add_argument("--api-url", default=None, help="Optional: OpenAI-kompatibler lokaler Server (z. B. http://127.0.0.1:8080/v1).")
    p_eval.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_eval.add_argument("--max-new-tokens", type=int, default=256)
    p_eval.add_argument("--report-out", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_agent = sub.add_parser("agent", help="Lokales Modell gegen CursorTouch/Windows-MCP ausführen & loggen.")
    p_agent.add_argument("--model", required=True, help="Lokaler Checkpoint-Pfad oder Modellname.")
    p_agent.add_argument("--task", required=True, help="Aufgabe für den Windows-MCP-Agenten.")
    p_agent.add_argument("--api-url", default=None, help="Optional: OpenAI-kompatibler lokaler Server.")
    p_agent.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_agent.add_argument("--max-steps", type=int, default=8)
    p_agent.add_argument("--mcp-command", default="uvx")
    p_agent.add_argument("--mcp-args", default="windows-mcp serve")
    p_agent.add_argument("--mock-mcp", action="store_true", help="Offline-Mock statt echtem Windows-MCP nutzen.")
    p_agent.add_argument("--log-path", default="data/trajectories/runs.jsonl")
    p_agent.set_defaults(func=_cmd_agent)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
