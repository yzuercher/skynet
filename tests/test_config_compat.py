"""Tests for transformers dtype compatibility and Windows PowerShell script safety."""

from __future__ import annotations

from pathlib import Path

from skynet.config import transformers_dtype_kwargs


def test_transformers_dtype_kwargs_version_selection() -> None:
    sentinel = object()
    assert transformers_dtype_kwargs(sentinel, version="4.46.0") == {"torch_dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="4.55.4") == {"torch_dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="4.56.0") == {"dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="4.56.0rc1") == {"dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="4.57.3") == {"dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="5.0.0.dev0") == {"dtype": sentinel}
    assert transformers_dtype_kwargs(sentinel, version="5.27.1") == {"dtype": sentinel}


def test_powershell_scripts_wrap_native_calls_and_have_utf8_bom() -> None:
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    ps1_files = sorted(scripts_dir.glob("*.ps1"))
    assert ps1_files, "Expected PowerShell scripts under scripts/"

    for script in ps1_files:
        raw = script.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{script.name} should have UTF-8 BOM for PS 5.1"
        text = raw.decode("utf-8-sig")
        assert "function Invoke-Checked" in text, f"{script.name} missing Invoke-Checked wrapper"
        assert "$env:PYTHONUTF8 = \"1\"" in text, f"{script.name} should set PYTHONUTF8=1"
        assert "& $VenvPython" not in text, (
            f"{script.name} must invoke $VenvPython via Invoke-Checked/Invoke-Capture "
            "so PowerShell 5.1 does not abort on native stderr warnings"
        )
