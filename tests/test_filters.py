"""Tests for anti-human-pleasing (anti-sycophancy) and anti-bloat filters."""

from __future__ import annotations

from skynet.correction.filters import (
    detect_sycophancy,
    sanitize_tool_turn,
    validate_training_target,
)
from skynet.mcp_bridge.format import format_tool_call


def test_rejects_german_and_english_sycophancy() -> None:
    de_hits = detect_sycophancy("Gerne! Du hast völlig recht, ich helfe dir sofort.")
    assert "de_gerne" in de_hits
    assert "de_voellig_recht" in de_hits

    en_hits = detect_sycophancy("Of course! I'd be happy to help. Let me know if you need anything else!")
    assert "en_certainly" in en_hits
    assert "en_happy_to_help" in en_hits
    assert "en_let_me_know" in en_hits

    verdict = validate_training_target("Gerne! Die Datei enthält 12 Zeilen.")
    assert not verdict.accepted
    assert any("sycophantic" in r for r in verdict.reasons)


def test_rejects_wrapper_narration_on_tool_turn_and_sanitizes() -> None:
    raw = 'Ich öffne jetzt Notepad.\n' + format_tool_call("App", {"mode": "launch", "name": "Notepad"})
    verdict = validate_training_target(raw)
    assert not verdict.accepted
    assert any("wrapper narration" in r for r in verdict.reasons)

    cleaned = sanitize_tool_turn(raw)
    assert cleaned is not None
    clean_verdict = validate_training_target(cleaned)
    assert clean_verdict.accepted
    assert clean_verdict.has_tool_calls


def test_rejects_bloated_expansion_unless_allowed() -> None:
    draft = "Prozess chrome.exe belegt 1420 MB Arbeitsspeicher auf dem System."
    bloated = draft + " " + ("Zusätzliche unnötige Erklärung ohne neuen Informationsgehalt. " * 6)

    rejected = validate_training_target(bloated, draft_text=draft, allow_expansion=False)
    assert not rejected.accepted
    assert any("max_expansion_ratio" in r for r in rejected.reasons)

    allowed = validate_training_target(bloated, draft_text=draft, allow_expansion=True)
    assert allowed.accepted


def test_accepts_concise_factual_disagreement() -> None:
    target = (
        "Nein. Windows-MCP ist ein MCP-Server ohne neuronale Gewichte; "
        "er stellt einem separaten Sprachmodell Windows-Tools bereit."
    )
    verdict = validate_training_target(target)
    assert verdict.accepted
    assert verdict.sycophancy_hits == []
