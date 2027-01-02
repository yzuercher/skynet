"""Command-line interface for Skynet Positivity."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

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


def _cmd_eval_horizon(args: argparse.Namespace) -> int:
    from skynet.agent.loop import OpenAICompatibleBackend, TransformersBackend
    from skynet.eval.horizon_metrics import (
        evaluate_horizon_predictions,
        load_horizon_eval_cases,
    )

    cases = load_horizon_eval_cases(args.eval_file)
    if args.api_url:
        backend = OpenAICompatibleBackend(base_url=args.api_url, model_name=args.model)
    else:
        backend = TransformersBackend(model_path=args.model, precision=args.precision)

    predictions = [
        backend.generate(case.messages, max_new_tokens=args.max_new_tokens) for case in cases
    ]
    report = evaluate_horizon_predictions(cases, predictions)
    summary = {
        "total_cases": report.total_cases,
        "signal_cases": report.signal_cases,
        "schema_validity_rate": round(report.schema_validity_rate, 4),
        "category_accuracy": round(report.category_accuracy, 4),
        "maturity_accuracy": round(report.maturity_accuracy, 4),
        "action_accuracy": round(report.action_accuracy, 4),
        "false_alert_rate": round(report.false_alert_rate, 4),
        "missed_alert_rate": round(report.missed_alert_rate, 4),
        "evidence_grounding_rate": round(report.evidence_grounding_rate, 4),
        "hype_rate": round(report.hype_rate, 4),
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


def _cmd_scan(args: argparse.Namespace) -> int:
    from skynet.agent.loop import OpenAICompatibleBackend, TransformersBackend
    from skynet.horizon.harness import HorizonScanningHarness
    from skynet.horizon.sources import HorizonSource, fetch_source, load_sources_config
    from skynet.mcp_bridge.client import StdioWindowsMCPClient

    if args.local_feed:
        sources = [
            HorizonSource(
                name="local-feed",
                kind="local_jsonl",
                url_or_path=args.local_feed,
                category="ai_software",
                max_items=50,
            )
        ]
    else:
        sources = load_sources_config(args.sources)

    items = []
    for src in sources:
        if not src.enabled:
            continue
        try:
            items.extend(fetch_source(src))
        except Exception as exc:
            print(f"[WARN] Quelle '{src.name}' fehlgeschlagen: {exc}", file=sys.stderr)

    if args.api_url:
        backend = OpenAICompatibleBackend(base_url=args.api_url, model_name=args.model)
    else:
        backend = TransformersBackend(model_path=args.model, precision=args.precision)

    harness = HorizonScanningHarness(
        store_path=args.store,
        trajectory_log_path=args.log_path,
        briefing_dir=args.briefing_dir,
    )

    async def _run() -> None:
        if args.notify_mcp:
            mcp_args = args.mcp_args.split() if args.mcp_args else ["windows-mcp", "serve"]
            async with StdioWindowsMCPClient(command=args.mcp_command, args=mcp_args) as client:
                report = await harness.scan_items(
                    items,
                    backend,
                    skip_known_urls=not args.rescan_known,
                    notify_client=client,
                )
        else:
            report = await harness.scan_items(
                items,
                backend,
                skip_known_urls=not args.rescan_known,
            )

        print(report.briefing_markdown)
        if report.briefing_path:
            print(f"Briefing gespeichert: {report.briefing_path}")
        if report.trajectory_path:
            print(f"Trajektorie für `skynet correct`: {report.trajectory_path}")

    asyncio.run(_run())
    return 0


def _evaluate_missing_suites(
    *,
    model_ref: str,
    api_url: str | None,
    precision: str,
    need_mcp: bool,
    need_horizon: bool,
    eval_mcp_file: str,
    eval_horizon_file: str,
    mcp_out: Path | None,
    horizon_out: Path | None,
    max_new_tokens_mcp: int,
    max_new_tokens_horizon: int,
) -> tuple[Any | None, Any | None]:
    from skynet.agent.loop import OpenAICompatibleBackend, TransformersBackend
    from skynet.eval.horizon_metrics import evaluate_horizon_predictions, load_horizon_eval_cases
    from skynet.eval.metrics import evaluate_predictions, load_eval_cases

    if not need_mcp and not need_horizon:
        return None, None

    if api_url:
        backend: Any = OpenAICompatibleBackend(base_url=api_url, model_name=model_ref)
    else:
        backend = TransformersBackend(model_path=model_ref, precision=precision)

    mcp_rep = None
    horizon_rep = None
    try:
        if need_mcp:
            cases = load_eval_cases(eval_mcp_file)
            preds = [
                backend.generate(case.messages, max_new_tokens=max_new_tokens_mcp) for case in cases
            ]
            mcp_rep = evaluate_predictions(cases, preds)
            if mcp_out is not None:
                mcp_out.parent.mkdir(parents=True, exist_ok=True)
                mcp_out.write_text(
                    json.dumps(asdict(mcp_rep), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
        if need_horizon:
            h_cases = load_horizon_eval_cases(eval_horizon_file)
            h_preds = [
                backend.generate(case.messages, max_new_tokens=max_new_tokens_horizon)
                for case in h_cases
            ]
            horizon_rep = evaluate_horizon_predictions(h_cases, h_preds)
            if horizon_out is not None:
                horizon_out.parent.mkdir(parents=True, exist_ok=True)
                horizon_out.write_text(
                    json.dumps(asdict(horizon_rep), indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
    finally:
        backend.close()

    return mcp_rep, horizon_rep


def _cmd_compare(args: argparse.Namespace) -> int:
    from skynet.config import resolve_local_model_path
    from skynet.eval.compare import (
        HORIZON_REPORT_FILENAME,
        MCP_REPORT_FILENAME,
        baseline_cache_dir_for_model,
        build_progress_history,
        compare_model_reports,
        discover_latest_merged_model,
        load_horizon_report,
        load_mcp_report,
        load_merge_audit,
        render_terminal_summary,
        resolve_original_base_model,
        write_comparison_artifacts,
    )

    outputs_root = Path(args.outputs_dir)
    explicit_report_mode = any(
        [
            args.baseline_mcp_report,
            args.candidate_mcp_report,
            args.baseline_horizon_report,
            args.candidate_horizon_report,
        ]
    )

    candidate_model = args.candidate
    if candidate_model is None and not explicit_report_mode and not args.candidate_dir:
        latest = discover_latest_merged_model(outputs_root)
        if latest is None:
            print(
                f"Keine trainierte Modellversion unter '{outputs_root}/*/merged' gefunden. "
                "Bitte zuerst trainieren oder `--candidate <pfad>` bzw. Report-Dateien angeben.",
                file=sys.stderr,
            )
            return 2
        candidate_model = str(latest)

    if args.baseline:
        baseline_model: str | None = resolve_local_model_path(args.baseline)
    elif not explicit_report_mode and not args.baseline_dir:
        traced_base = resolve_original_base_model(candidate_model)
        baseline_model = resolve_local_model_path(traced_base)
    else:
        baseline_model = None

    if args.baseline_dir:
        baseline_dir = Path(args.baseline_dir)
    elif baseline_model is not None:
        baseline_dir = baseline_cache_dir_for_model(baseline_model, outputs_root=outputs_root)
    else:
        baseline_dir = None

    if args.candidate_dir:
        candidate_dir = Path(args.candidate_dir)
    elif candidate_model is not None and Path(candidate_model).is_dir():
        candidate_dir = Path(candidate_model)
    elif candidate_model is not None:
        candidate_dir = outputs_root / f"eval_{Path(candidate_model).name}"
    else:
        candidate_dir = None

    if explicit_report_mode:
        want_mcp = bool(args.baseline_mcp_report and args.candidate_mcp_report)
        want_horizon = bool(args.baseline_horizon_report and args.candidate_horizon_report)
    else:
        want_mcp = args.suite in ("both", "mcp")
        want_horizon = args.suite in ("both", "horizon")

    base_mcp_path = (
        Path(args.baseline_mcp_report)
        if args.baseline_mcp_report
        else (baseline_dir / MCP_REPORT_FILENAME if baseline_dir else None)
    )
    cand_mcp_path = (
        Path(args.candidate_mcp_report)
        if args.candidate_mcp_report
        else (candidate_dir / MCP_REPORT_FILENAME if candidate_dir else None)
    )
    base_hz_path = (
        Path(args.baseline_horizon_report)
        if args.baseline_horizon_report
        else (baseline_dir / HORIZON_REPORT_FILENAME if baseline_dir else None)
    )
    cand_hz_path = (
        Path(args.candidate_horizon_report)
        if args.candidate_horizon_report
        else (candidate_dir / HORIZON_REPORT_FILENAME if candidate_dir else None)
    )

    base_mcp = None
    cand_mcp = None
    base_hz = None
    cand_hz = None

    if not args.force_eval:
        if want_mcp and base_mcp_path and base_mcp_path.is_file():
            base_mcp = load_mcp_report(base_mcp_path)
        if want_mcp and cand_mcp_path and cand_mcp_path.is_file():
            cand_mcp = load_mcp_report(cand_mcp_path)
        if want_horizon and base_hz_path and base_hz_path.is_file():
            base_hz = load_horizon_report(base_hz_path)
        if want_horizon and cand_hz_path and cand_hz_path.is_file():
            cand_hz = load_horizon_report(cand_hz_path)

    need_base_mcp = want_mcp and base_mcp is None
    need_base_hz = want_horizon and base_hz is None
    need_cand_mcp = want_mcp and cand_mcp is None
    need_cand_hz = want_horizon and cand_hz is None

    if args.reports_only or explicit_report_mode:
        if need_base_mcp or need_base_hz or need_cand_mcp or need_cand_hz:
            missing = []
            if need_base_mcp:
                missing.append(f"Baseline-MCP ({base_mcp_path})")
            if need_cand_mcp:
                missing.append(f"Candidate-MCP ({cand_mcp_path})")
            if need_base_hz:
                missing.append(f"Baseline-Horizon ({base_hz_path})")
            if need_cand_hz:
                missing.append(f"Candidate-Horizon ({cand_hz_path})")
            print(
                "Fehlende Eval-Reports im `--reports-only`-Modus: " + ", ".join(missing),
                file=sys.stderr,
            )
            return 2
    else:
        if need_base_mcp or need_base_hz:
            if not baseline_model:
                print("Für die Baseline-Evaluation fehlt `--baseline`.", file=sys.stderr)
                return 2
            print(f"[Baseline] Bewerte Originalmodell ({baseline_model}) -> {baseline_dir} ...")
            eval_base_mcp, eval_base_hz = _evaluate_missing_suites(
                model_ref=baseline_model,
                api_url=args.baseline_api_url or args.api_url,
                precision=args.precision,
                need_mcp=need_base_mcp,
                need_horizon=need_base_hz,
                eval_mcp_file=args.eval_mcp_file,
                eval_horizon_file=args.eval_horizon_file,
                mcp_out=base_mcp_path,
                horizon_out=base_hz_path,
                max_new_tokens_mcp=args.max_new_tokens_mcp,
                max_new_tokens_horizon=args.max_new_tokens_horizon,
            )
            if eval_base_mcp is not None:
                base_mcp = eval_base_mcp
            if eval_base_hz is not None:
                base_hz = eval_base_hz

        if need_cand_mcp or need_cand_hz:
            if not candidate_model:
                print("Für die Kandidaten-Evaluation fehlt `--candidate`.", file=sys.stderr)
                return 2
            print(f"[Aktuell] Bewerte Version ({candidate_model}) -> {candidate_dir} ...")
            eval_cand_mcp, eval_cand_hz = _evaluate_missing_suites(
                model_ref=candidate_model,
                api_url=args.candidate_api_url or args.api_url,
                precision=args.precision,
                need_mcp=need_cand_mcp,
                need_horizon=need_cand_hz,
                eval_mcp_file=args.eval_mcp_file,
                eval_horizon_file=args.eval_horizon_file,
                mcp_out=cand_mcp_path,
                horizon_out=cand_hz_path,
                max_new_tokens_mcp=args.max_new_tokens_mcp,
                max_new_tokens_horizon=args.max_new_tokens_horizon,
            )
            if eval_cand_mcp is not None:
                cand_mcp = eval_cand_mcp
            if eval_cand_hz is not None:
                cand_hz = eval_cand_hz

    baseline_label = args.baseline_label or (
        baseline_model
        or (str(baseline_dir) if baseline_dir else str(base_mcp_path or base_hz_path))
    )
    candidate_label = args.candidate_label or (
        candidate_model
        or (str(candidate_dir) if candidate_dir else str(cand_mcp_path or cand_hz_path))
    )

    merge_audit = load_merge_audit(candidate_dir) if candidate_dir is not None else None
    history = build_progress_history(
        baseline_label=Path(baseline_label).name if baseline_label else "Original",
        baseline_report_dir=baseline_dir,
        outputs_root=outputs_root,
    )

    comparison = compare_model_reports(
        baseline_label=baseline_label,
        candidate_label=candidate_label,
        baseline_mcp=base_mcp,
        candidate_mcp=cand_mcp,
        baseline_horizon=base_hz,
        candidate_horizon=cand_hz,
        merge_audit=merge_audit,
        history=history,
    )

    print(render_terminal_summary(comparison))

    if not args.no_save:
        default_dir = candidate_dir if candidate_dir is not None else outputs_root
        json_out = args.json_out or (default_dir / "comparison_report.json")
        md_out = args.md_out or (default_dir / "comparison_report.md")
        html_out = args.html_out or (default_dir / "comparison_report.html")
        svg_out = args.svg_out or (default_dir / "comparison_pillar.svg")
        written = write_comparison_artifacts(
            comparison,
            json_out=json_out,
            md_out=md_out,
            html_out=html_out,
            svg_out=svg_out,
        )
        print("Vergleichs-Reports gespeichert:")
        print(f"  - Markdown: {written['md']}")
        print(f"  - HTML:     {written['html']}")
        print(f"  - SVG:      {written['svg']}")
        print(f"  - JSON:     {written['json']}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skynet",
        description="Skynet Positivity: Korrektives Token-Span-Training für Windows-MCP & Horizon Scanning.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser("download", help="Basismodell (Standard: Qwen/Qwen2.5-7B-Instruct) lokal herunterladen.")
    p_dl.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="HuggingFace-Modell-ID.")
    p_dl.add_argument("--output", default=None, help="Zielordner (Standard: models/<Modellname>).")
    p_dl.set_defaults(func=_cmd_download)

    p_val = sub.add_parser("validate", help="Datensätze mit Anti-Bloat, Anti-Hype & Schema prüfen.")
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

    p_corr = sub.add_parser("correct", help="Aufgezeichnete Windows-MCP- oder Horizon-Trajektorien interaktiv korrigieren.")
    p_corr.add_argument("--trajectories", default="data/trajectories", help="JSONL-Datei oder Ordner.")
    p_corr.add_argument("--output", default="data/corrections.local.jsonl", help="Ziel-JSONL für Korrekturen.")
    p_corr.set_defaults(func=_cmd_correct)

    p_eval = sub.add_parser("eval", help="Modell objektiv auf Windows-MCP-Genauigkeit, Anti-Sycophancy & Bloat prüfen.")
    p_eval.add_argument("--model", required=True, help="Lokaler Checkpoint-Pfad oder Modellname.")
    p_eval.add_argument("--eval-file", default="data/eval_windows_mcp.jsonl")
    p_eval.add_argument("--api-url", default=None, help="Optional: OpenAI-kompatibler lokaler Server (z. B. http://127.0.0.1:8080/v1).")
    p_eval.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_eval.add_argument("--max-new-tokens", type=int, default=256)
    p_eval.add_argument("--report-out", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_eval_h = sub.add_parser("eval-horizon", help="Modell objektiv auf Horizon-Scanning-Metriken (False-Alert, Grounding, Anti-Hype) prüfen.")
    p_eval_h.add_argument("--model", required=True, help="Lokaler Checkpoint-Pfad oder Modellname.")
    p_eval_h.add_argument("--eval-file", default="data/eval_horizon_scanning.jsonl")
    p_eval_h.add_argument("--api-url", default=None)
    p_eval_h.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_eval_h.add_argument("--max-new-tokens", type=int, default=320)
    p_eval_h.add_argument("--report-out", default=None)
    p_eval_h.set_defaults(func=_cmd_eval_horizon)

    p_cmp = sub.add_parser(
        "compare",
        help="Trainingsfortschritt zwischen Originalmodell und neuester Version objektiv vergleichen.",
    )
    p_cmp.add_argument(
        "--baseline",
        default=None,
        help="Originalmodell (Standard: automatisch aus merge_report.json zurückverfolgt, Fallback Qwen/Qwen2.5-7B-Instruct).",
    )
    p_cmp.add_argument(
        "--candidate",
        default=None,
        help="Trainierte Modellversion (Standard: automatisch neueste Version unter outputs/*/merged).",
    )
    p_cmp.add_argument("--baseline-dir", default=None, help="Ordner für gecachte Original-Eval-Reports.")
    p_cmp.add_argument("--candidate-dir", default=None, help="Ordner mit Eval-Reports der Zielversion.")
    p_cmp.add_argument("--baseline-mcp-report", default=None, help="Optional: direkte MCP-Report-JSON der Baseline.")
    p_cmp.add_argument("--candidate-mcp-report", default=None, help="Optional: direkte MCP-Report-JSON der Zielversion.")
    p_cmp.add_argument("--baseline-horizon-report", default=None, help="Optional: direkte Horizon-Report-JSON der Baseline.")
    p_cmp.add_argument("--candidate-horizon-report", default=None, help="Optional: direkte Horizon-Report-JSON der Zielversion.")
    p_cmp.add_argument("--baseline-label", default=None, help="Anzeigename für das Originalmodell.")
    p_cmp.add_argument("--candidate-label", default=None, help="Anzeigename für die neue Version.")
    p_cmp.add_argument("--suite", default="both", choices=["both", "mcp", "horizon"])
    p_cmp.add_argument("--eval-mcp-file", default="data/eval_windows_mcp.jsonl")
    p_cmp.add_argument("--eval-horizon-file", default="data/eval_horizon_scanning.jsonl")
    p_cmp.add_argument("--outputs-dir", default="outputs", help="Wurzelordner für Runden-Verlauf & Baseline-Cache.")
    p_cmp.add_argument("--api-url", default=None, help="Optional: OpenAI-kompatibler Server für beide Modelle.")
    p_cmp.add_argument("--baseline-api-url", default=None, help="Optional: OpenAI-kompatibler Server nur für Baseline.")
    p_cmp.add_argument("--candidate-api-url", default=None, help="Optional: OpenAI-kompatibler Server nur für Zielversion.")
    p_cmp.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_cmp.add_argument("--max-new-tokens-mcp", type=int, default=256)
    p_cmp.add_argument("--max-new-tokens-horizon", type=int, default=320)
    p_cmp.add_argument("--force-eval", action="store_true", help="Gecachte Reports ignorieren und neu bewerten.")
    p_cmp.add_argument("--reports-only", action="store_true", help="Nur vorhandene JSON-Reports vergleichen (kein Modell laden).")
    p_cmp.add_argument("--json-out", default=None, help="Zielpfad für comparison_report.json.")
    p_cmp.add_argument("--md-out", default=None, help="Zielpfad für comparison_report.md.")
    p_cmp.add_argument("--html-out", default=None, help="Zielpfad für comparison_report.html.")
    p_cmp.add_argument("--svg-out", default=None, help="Zielpfad für Electric-Blue Pillar-Chart (.svg).")
    p_cmp.add_argument("--no-save", action="store_true", help="Keine Vergleichs-Dateien schreiben, nur Terminalausgabe.")
    p_cmp.set_defaults(func=_cmd_compare)

    p_scan = sub.add_parser("scan", help="Horizon-Scanning-Harness über Quellenliste laufen lassen & Delta-Briefing erstellen.")
    p_scan.add_argument("--model", required=True, help="Lokaler Checkpoint-Pfad oder Modellname.")
    p_scan.add_argument("--sources", default="configs/horizon_sources.yaml", help="YAML/JSON-Quellenliste.")
    p_scan.add_argument("--local-feed", default=None, help="Optional: lokaler JSONL-Feed statt Live-Quellen.")
    p_scan.add_argument("--api-url", default=None)
    p_scan.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    p_scan.add_argument("--store", default="data/horizon/signals.jsonl")
    p_scan.add_argument("--briefing-dir", default="outputs/horizon")
    p_scan.add_argument("--log-path", default="data/trajectories/horizon_runs.jsonl")
    p_scan.add_argument("--rescan-known", action="store_true", help="Bereits indexierte URLs erneut prüfen.")
    p_scan.add_argument("--notify-mcp", action="store_true", help="Windows-MCP Toast nur bei echten 'alert'-Signalen senden.")
    p_scan.add_argument("--mcp-command", default="uvx")
    p_scan.add_argument("--mcp-args", default="windows-mcp serve")
    p_scan.set_defaults(func=_cmd_scan)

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
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            with contextlib.suppress(OSError, ValueError):
                reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
