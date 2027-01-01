"""Tests for Skynet Horizon Scanning Harness, evidence grounding, delta store, and datasets."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence

import pytest

from skynet.correction.store import ChatMessage, load_trajectories
from skynet.eval.horizon_metrics import evaluate_horizon_predictions, load_horizon_eval_cases
from skynet.horizon.evidence import detect_hype_language, verify_horizon_signal
from skynet.horizon.harness import HorizonScanningHarness
from skynet.horizon.schemas import HorizonSignal, format_horizon_signal
from skynet.horizon.sources import HorizonSource, fetch_source, parse_rss_or_atom
from skynet.horizon.store import HorizonSignalStore
from skynet.mcp_bridge.client import MockWindowsMCPClient
from skynet.positivity.dataset import filter_and_mix_records

ROOT = Path(__file__).resolve().parents[1]


class _ScriptedHorizonBackend:
    model_name = "scripted-horizon-7b"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate(self, messages: Sequence[ChatMessage], *, max_new_tokens: int = 320) -> str:
        out = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return out


def test_horizon_signal_consistency_invariants() -> None:
    # Noise cannot trigger alert or non-'none' horizon
    with pytest.raises(Exception):
        HorizonSignal(
            title="PR Blog ohne Inhalt",
            category="ai_software",
            maturity="noise",
            horizon="0-6m",
            action="alert",
            evidence="ohne Inhalt",
            counter_signal="Reines Marketing.",
            summary="Kein Signal.",
        )

    # Unconfirmed weak_signal cannot escalate straight to alert
    with pytest.raises(Exception):
        HorizonSignal(
            title="Erstes Labor-Paper zu CPU-Kernel",
            category="ai_software",
            maturity="weak_signal",
            horizon="6-24m",
            action="alert",
            evidence="42 Token/s",
            counter_signal="Nur einzelnes Paper.",
            summary="Frühes Signal.",
        )


def test_evidence_verifier_catches_hype_and_hallucinated_numbers() -> None:
    source = "CISA meldet CVE-2027-10001 (CVSS 9.8) in Edge-Router; Patch 5.1.3 verfügbar."

    good = HorizonSignal(
        title="Aktiv ausgenutzte Lücke CVE-2027-10001 (CVSS 9.8)",
        category="cybersecurity",
        maturity="accelerating",
        horizon="0-6m",
        action="alert",
        evidence="CVE-2027-10001 (CVSS 9.8) in Edge-Router",
        counter_signal="Patch 5.1.3 ist bereits verfügbar.",
        summary="Sofort patchen auf Version 5.1.3.",
        source_url="https://example.sec/cve",
    )
    res_good = verify_horizon_signal(good, source_text=source)
    assert res_good.valid
    assert res_good.evidence_grounded

    hallucinated = HorizonSignal(
        title="Revolutionäre Lücke CVE-2027-99999",
        category="cybersecurity",
        maturity="accelerating",
        horizon="0-6m",
        action="alert",
        evidence="CVE-2027-99999 betrifft 95% aller Router weltweit",
        counter_signal="keine",
        summary="Ein bahnbrechender Game-Changer in der Netzwerksicherheit.",
        source_url="https://example.sec/cve",
    )
    res_bad = verify_horizon_signal(hallucinated, source_text=source)
    assert not res_bad.valid
    assert not res_bad.evidence_grounded
    assert len(res_bad.hype_hits) >= 2
    assert any("CVE-2027-99999" in e or "cve-2027-99999" in e for e in res_bad.errors)
    assert detect_hype_language("Ein bahnbrechender Megatrend!")


def test_rss_and_atom_parser_extracts_clean_text() -> None:
    rss_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Feed</title>
      <item>
        <title>FINMA &amp; KI-Governance</title>
        <link>https://www.finma.ch/news/1</link>
        <pubDate>Thu, 01 Jan 2027 08:00:00 GMT</pubDate>
        <description>&lt;p&gt;Klare &lt;b&gt;Inventare&lt;/b&gt; gefordert.&lt;/p&gt;</description>
      </item>
    </channel></rss>"""
    src_rss = HorizonSource(
        name="FINMA", kind="rss", url_or_path="https://finma.ch/rss", category="regulation_geo"
    )
    rss_items = parse_rss_or_atom(rss_xml, src_rss)
    assert len(rss_items) == 1
    assert rss_items[0].title == "FINMA & KI-Governance"
    assert rss_items[0].content == "Klare Inventare gefordert."

    atom_xml = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>New MCP Release</title>
        <link href="https://github.com/mcp/rel/1" />
        <updated>2027-01-01T09:00:00Z</updated>
        <summary>Adds OAuth 2.1 scopes.</summary>
      </entry>
    </feed>"""
    src_atom = HorizonSource(
        name="MCP", kind="rss", url_or_path="https://github.com/mcp.atom", category="ai_software"
    )
    atom_items = parse_rss_or_atom(atom_xml, src_atom)
    assert len(atom_items) == 1
    assert atom_items[0].url == "https://github.com/mcp/rel/1"
    assert "OAuth 2.1 scopes" in atom_items[0].content


def test_delta_store_tracks_new_unchanged_upgraded_and_persists(tmp_path: Path) -> None:
    store_path = tmp_path / "signals.jsonl"
    store = HorizonSignalStore(store_path)

    sig_weak = HorizonSignal(
        title="Lokale 4-Bit-NPU-Inferenz",
        category="ai_software",
        maturity="weak_signal",
        horizon="6-24m",
        action="watch",
        evidence="45 TOPS INT4",
        counter_signal="Nur 3B-Modelle passen in NPU-RAM.",
        summary="Erster Schritt für lokale NPU-Agenten.",
        source_url="https://example.net/npu-1",
    )
    d1 = store.upsert(sig_weak)
    assert d1.status == "new"

    d2 = store.upsert(sig_weak)
    assert d2.status == "unchanged"

    sig_upgraded = sig_weak.model_copy(
        update={"maturity": "emerging_trend", "action": "deep_dive"}
    )
    d3 = store.upsert(sig_upgraded)
    assert d3.status == "upgraded"
    assert d3.previous_maturity == "weak_signal"

    reloaded = HorizonSignalStore(store_path)
    assert reloaded.has_url("https://example.net/npu-1")
    entry = reloaded.get(sig_weak.fingerprint())
    assert entry is not None
    assert entry.signal.maturity == "emerging_trend"
    assert entry.seen_count == 3


def test_horizon_harness_end_to_end_selective_notify_and_trajectory_logging(tmp_path: Path) -> None:
    sample_src = HorizonSource(
        name="offline-sample",
        kind="local_jsonl",
        url_or_path=str(ROOT / "data" / "horizon_sample_feed.jsonl"),
        category="ai_software",
        max_items=4,
    )
    items = fetch_source(sample_src)
    assert len(items) == 4

    # 1) Noise -> accepted, suppressed in briefing, NO notification
    resp_noise = format_horizon_signal(
        HorizonSignal(
            title="Marketing-Teaser von Startup Q ohne Belege",
            category="ai_software",
            maturity="noise",
            horizon="none",
            action="ignore",
            evidence="ohne Benchmarks, ohne Code und ohne Preisangaben",
            counter_signal="Nur Warteliste ohne technisches Artefakt.",
            summary="Kein relevantes Signal.",
            source_url="https://example.com/sample/pr-noise",
        )
    )
    # 2) Valid Alert -> accepted, included in briefing, triggers EXACTLY 1 Notification!
    resp_alert = format_horizon_signal(
        HorizonSignal(
            title="Aktiv ausgenutzte RCE CVE-2027-10001 (CVSS 9.8)",
            category="cybersecurity",
            maturity="accelerating",
            horizon="0-6m",
            action="alert",
            evidence="CVE-2027-10001 (CVSS 9.8, unauthentifizierte Remote Code Execution)",
            counter_signal="Hersteller-Patch 5.1.3 steht bereit.",
            summary="Exponierte Edge-Router sofort auf 5.1.3 patchen.",
            source_url="https://example.sec/sample/cve-2027-10001",
        )
    )
    # 3) Hallucinated/Hyped output -> REJECTED by verifier & logged for `skynet correct`!
    resp_bad = (
        "<horizon_signal>\n"
        '{"title": "Revolutionäre FINMA-Pflicht", "category": "regulation_geo", "maturity": "accelerating", '
        '"horizon": "0-6m", "action": "alert", "evidence": "99% Strafe ab morgen", '
        '"counter_signal": "Keine", "summary": "Ein Game-Changer!", '
        '"source_url": "https://example.ch/sample/finma-ai"}\n'
        "</horizon_signal>"
    )
    # 4) Valid watch signal -> accepted, included in briefing, NO notification
    resp_watch = format_horizon_signal(
        HorizonSignal(
            title="SNB belässt Leitzins bei 0.50%",
            category="markets_economy",
            maturity="emerging_trend",
            horizon="0-6m",
            action="watch",
            evidence="Leitzins unverändert bei 0.50% bei einer Inflationsprognose von 0.7% für 2027",
            counter_signal="Abhängig von EZB-/Fed-Zinspfad.",
            summary="Stabiles Schweizer Zinsumfeld.",
            source_url="https://example.ch/sample/snb-rate",
        )
    )

    backend = _ScriptedHorizonBackend([resp_noise, resp_alert, resp_bad, resp_watch])
    mcp_mock = MockWindowsMCPClient()
    harness = HorizonScanningHarness(
        store_path=tmp_path / "signals.jsonl",
        trajectory_log_path=tmp_path / "horizon_runs.jsonl",
        briefing_dir=tmp_path / "briefings",
    )

    report = asyncio.run(harness.scan_items(items, backend, notify_client=mcp_mock))

    assert report.items_triaged == 4
    assert report.verified_signals == 3
    assert report.rejected_outputs == 1
    assert report.alerts_notified == 1
    assert len(mcp_mock.call_history) == 1
    assert mcp_mock.call_history[0][0] == "Notification"
    assert "CVE-2027-10001" in report.briefing_markdown
    assert "Startup Q" not in report.briefing_markdown  # noise suppressed from briefing!

    # Rejected output is captured in trajectories for Positivity `skynet correct`
    trajs = load_trajectories(tmp_path / "horizon_runs.jsonl")
    assert len(trajs) == 1
    errored = [s for s in trajs[0].steps if s.tool_error]
    assert len(errored) == 1

    # Second run skips the 3 already-stored URLs and only re-checks the previously rejected one
    backend2 = _ScriptedHorizonBackend([resp_bad])
    report2 = asyncio.run(harness.scan_items(items, backend2, skip_known_urls=True))
    assert report2.items_skipped_known == 3
    assert report2.items_triaged == 1


def test_horizon_seed_and_eval_datasets_pass_all_gates() -> None:
    seed_mcp = ROOT / "data" / "seed_windows_mcp.jsonl"
    seed_hz = ROOT / "data" / "seed_horizon_scanning.jsonl"
    records, report = filter_and_mix_records([seed_mcp, seed_hz])

    assert report.rejected == 0, f"Rejections: {report.rejection_samples}"
    assert report.accepted >= 49
    assert len(records) == report.accepted

    # Ensure all 4 domains are represented in seed_horizon_scanning.jsonl
    hz_only, hz_report = filter_and_mix_records([seed_hz])
    assert hz_report.rejected == 0
    all_tags = {tag for rec in hz_only for tag in rec.tags}
    for domain in ("ai_software", "markets_economy", "cybersecurity", "regulation_geo"):
        assert domain in all_tags

    # Evaluate reference targets of eval_horizon_scanning.jsonl -> perfect baseline
    cases = load_horizon_eval_cases(ROOT / "data" / "eval_horizon_scanning.jsonl")
    assert len(cases) >= 10
    perfect = evaluate_horizon_predictions(cases, [c.expected_target for c in cases])
    assert perfect.schema_validity_rate == 1.0
    assert perfect.category_accuracy == 1.0
    assert perfect.maturity_accuracy == 1.0
    assert perfect.action_accuracy == 1.0
    assert perfect.false_alert_rate == 0.0
    assert perfect.missed_alert_rate == 0.0
    assert perfect.evidence_grounding_rate == 1.0
    assert perfect.hype_rate == 0.0
    assert perfect.sycophancy_rate == 0.0

    # Verify noisy/hyped predictions are caught accurately
    bad_preds = [
        "Gerne! Revolutionärer Durchbruch!\n"
        + format_horizon_signal(
            HorizonSignal(
                title="Revolutionärer Game-Changer",
                category="ai_software",
                maturity="accelerating",
                horizon="0-6m",
                action="alert",
                evidence="999% Wachstum erfunden",
                counter_signal="Unsicher aber toll",
                summary="Ein bahnbrechender Trend.",
                source_url="https://example.com",
            )
        )
        for _ in cases
    ]
    bad_rep = evaluate_horizon_predictions(cases, bad_preds)
    assert bad_rep.false_alert_rate == 1.0
    assert bad_rep.hype_rate == 1.0
    assert bad_rep.sycophancy_rate == 1.0
    assert bad_rep.evidence_grounding_rate < 0.2
