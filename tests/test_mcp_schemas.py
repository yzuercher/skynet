"""Tests for all 21 CursorTouch/Windows-MCP tool schemas and seed/eval datasets."""

from __future__ import annotations

from pathlib import Path

from skynet.correction.filters import validate_training_target
from skynet.eval.metrics import load_eval_cases
from skynet.mcp_bridge.schemas import WINDOWS_MCP_TOOLS, validate_tool_call
from skynet.positivity.dataset import filter_and_mix_records

ROOT = Path(__file__).resolve().parents[1]


def test_all_21_windows_mcp_tools_registered() -> None:
    expected = {
        "Screenshot",
        "Snapshot",
        "DisplayInventory",
        "App",
        "Click",
        "Type",
        "Scroll",
        "Move",
        "Shortcut",
        "MultiSelect",
        "MultiEdit",
        "Wait",
        "WaitFor",
        "Clipboard",
        "Notification",
        "PowerShell",
        "FileSystem",
        "Registry",
        "Process",
        "Scrape",
        "ControlStatus",
    }
    assert set(WINDOWS_MCP_TOOLS.keys()) == expected


def test_schema_validation_catches_common_llm_mistakes() -> None:
    assert validate_tool_call("App", {"mode": "launch", "name": "Notepad"}).valid
    assert not validate_tool_call("App", {"mode": "open", "name": "Notepad"}).valid
    assert not validate_tool_call("TaskManager", {"limit": 5}).valid
    assert not validate_tool_call("Shortcut", {"keys": "ctrl+s"}).valid
    assert not validate_tool_call("Snapshot", {"window": "chrome", "display": [0]}).valid
    assert not validate_tool_call("Click", {"button": "left"}).valid
    assert not validate_tool_call("Wait", {"duration": -2}).valid


def test_seed_dataset_passes_anti_bloat_and_mcp_validation() -> None:
    seed_file = ROOT / "data" / "seed_windows_mcp.jsonl"
    records, report = filter_and_mix_records([seed_file])

    assert report.total_loaded >= 20
    assert report.rejected == 0, f"Seed dataset rejections: {report.rejection_samples}"
    assert report.accepted == report.total_loaded
    assert report.corrective_examples >= 10
    assert report.pure_positive_examples >= 5
    assert len(records) == report.accepted


def test_eval_dataset_reference_targets_are_clean() -> None:
    eval_file = ROOT / "data" / "eval_windows_mcp.jsonl"
    cases = load_eval_cases(eval_file)
    assert len(cases) >= 8
    for case in cases:
        verdict = validate_training_target(case.expected_target)
        assert verdict.accepted, f"Eval case {case.id} failed filter: {verdict.reasons}"
