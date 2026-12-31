"""Tests for the agent loop + interactive correction workflow + replay mixing."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Sequence

from skynet.agent.loop import run_agent_episode
from skynet.correction.store import ChatMessage, load_records
from skynet.correction.workflow import build_correction_from_step, run_interactive_review
from skynet.mcp_bridge.client import MockWindowsMCPClient
from skynet.mcp_bridge.format import format_tool_call
from skynet.positivity.dataset import filter_and_mix_records


class _ScriptedBackend:
    model_name = "scripted-test"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def generate(self, messages: Sequence[ChatMessage], *, max_new_tokens: int = 256) -> str:
        out = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return out


def test_agent_episode_logs_error_and_correction_workflow_fixes_it(tmp_path: Path) -> None:
    log_file = tmp_path / "runs.jsonl"
    corr_file = tmp_path / "corrections.jsonl"

    bad_tool_turn = (
        "Gerne! Ich öffne Notepad.\n"
        + format_tool_call("App", {"mode": "open", "name": "Notepad"})
    )
    good_tool_turn = format_tool_call("App", {"mode": "launch", "name": "Notepad"})

    backend = _ScriptedBackend([bad_tool_turn, good_tool_turn, "Notepad gestartet."])
    client = MockWindowsMCPClient()

    traj = asyncio.run(
        run_agent_episode(
            "Öffne Notepad.",
            backend,
            client,
            max_steps=4,
            trajectory_log_path=log_file,
        )
    )

    assert traj.succeeded is True
    assert len(traj.steps) == 3
    assert traj.steps[0].tool_error is not None  # mode="open" rejected by schema
    assert traj.steps[1].tool_error is None

    # Convert failed/bloated step 0 into a positive corrective training example
    outcome = build_correction_from_step(
        traj.steps[0],
        good_tool_turn,
        output_path=corr_file,
    )
    assert outcome.saved is True
    assert outcome.record is not None
    assert outcome.record.draft == bad_tool_turn
    assert outcome.record.target == good_tool_turn

    # Verify interactive review with scripted input (auto-strip or skip)
    inputs = iter(["s", "p", "q"])
    saved = run_interactive_review(
        log_file,
        corr_file,
        input_fn=lambda _prompt: next(inputs),
        print_fn=lambda _msg: None,
    )
    assert saved == 1

    # Step 0 (initial prompt) and Step 1 (post-error prompt) have distinct contexts -> 2 records.
    loaded = load_records([corr_file])
    assert len(loaded) == 2

    # Saving the exact same step 0 correction again deduplicates cleanly back to 2.
    build_correction_from_step(traj.steps[0], good_tool_turn, output_path=corr_file)
    assert len(load_records([corr_file], deduplicate=True)) == 2
    assert len(load_records([corr_file], deduplicate=False)) == 3

    seed_path = Path(__file__).resolve().parents[1] / "data" / "seed_windows_mcp.jsonl"
    mixed, report = filter_and_mix_records([corr_file], replay_files=[seed_path], replay_ratio=0.5)
    assert report.accepted == 2
    assert report.replay_examples == 1
    assert len(mixed) == 3
