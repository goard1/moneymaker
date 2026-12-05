"""Tests for Moneymaker all-in-one launcher helpers and AI mode overrides."""

from __future__ import annotations

from pathlib import Path

from src.ai.providers import MockAIReviewer
from src.execution.runner import _build_ai_gate
from src.launcher import (
    _ensure_runtime_files,
    is_real_secret,
    mask_secret,
    upsert_env_vars,
)
from src.models import AppConfig


def test_is_real_secret_and_mask() -> None:
    assert not is_real_secret("")
    assert not is_real_secret("your_bybit_api_key")
    assert not is_real_secret("placeholder_key_12345")
    assert not is_real_secret("short")
    assert is_real_secret("AIzaSyD1234567890abcdef")
    assert mask_secret("your_gemini_api_key") == "미설정"
    assert mask_secret("AIzaSyD1234567890abcdef") == "AIza****cdef"


def test_upsert_env_vars_preserves_comments_and_updates(tmp_path: Path, monkeypatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Header comment\n"
        "BYBIT_API_KEY=your_bybit_api_key\n"
        "GEMINI_API_KEY=your_gemini_api_key\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("BYBIT_API_KEY", raising=False)
    monkeypatch.delenv("MONEYMAKER_AI_MODE", raising=False)

    upsert_env_vars(
        env_file,
        {
            "BYBIT_API_KEY": "REAL_BYBIT_KEY_12345",
            "MONEYMAKER_AI_MODE": "local",
        },
    )

    content = env_file.read_text(encoding="utf-8")
    assert "# Header comment" in content
    assert "BYBIT_API_KEY=REAL_BYBIT_KEY_12345" in content
    assert "GEMINI_API_KEY=your_gemini_api_key" in content
    assert "MONEYMAKER_AI_MODE=local" in content


def test_ensure_runtime_files_bootstraps_standalone_dir(tmp_path: Path) -> None:
    res_root = tmp_path / "bundled"
    app_root = tmp_path / "standalone_exe_dir"
    (res_root / "config").mkdir(parents=True)
    (res_root / "web").mkdir(parents=True)
    (res_root / "config" / "settings_sweep_active.yaml").write_text("a: 1\n", encoding="utf-8")
    (res_root / "web" / "diagonal_trendline_chart.html").write_text("<html/>", encoding="utf-8")
    (res_root / ".env.example").write_text("BYBIT_API_KEY=your_bybit_api_key\n", encoding="utf-8")
    app_root.mkdir()

    _ensure_runtime_files(app_root, res_root)

    assert (app_root / "config" / "settings_sweep_active.yaml").exists()
    assert (app_root / "web" / "diagonal_trendline_chart.html").exists()
    assert (app_root / ".env").exists()
    assert (app_root / "logs").is_dir()


def test_build_ai_gate_respects_moneymaker_ai_mode(monkeypatch) -> None:
    cfg = AppConfig.from_yaml("config/settings_sweep_active.yaml")

    monkeypatch.setenv("MONEYMAKER_AI_MODE", "off")
    assert _build_ai_gate(cfg, force_mock=False) is None

    monkeypatch.setenv("MONEYMAKER_AI_MODE", "local")
    gate = _build_ai_gate(cfg, force_mock=False)
    assert gate is not None
    assert isinstance(gate.reviewer, MockAIReviewer)


def test_apply_compound_env_override(monkeypatch) -> None:
    from src.execution.runner import _apply_compound_env_override

    cfg = AppConfig.from_yaml("config/settings_sweep_active.yaml")
    monkeypatch.setenv("MONEYMAKER_COMPOUND_MODE", "method1")
    _apply_compound_env_override(cfg)
    assert cfg.risk.profit_sweep.compound_enabled is True
    assert cfg.risk.profit_sweep.compound_mode == "step_10pct"
    assert cfg.risk.profit_sweep.compound_max_mult == 5.0
    assert cfg.risk.profit_sweep.compound_reset_on_blowup is True

    monkeypatch.setenv("MONEYMAKER_COMPOUND_MODE", "fixed")
    _apply_compound_env_override(cfg)
    assert cfg.risk.profit_sweep.compound_enabled is False

