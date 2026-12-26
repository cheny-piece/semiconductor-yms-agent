from __future__ import annotations

from app.config import get_settings


def test_conftest_env_mutation_does_not_leak_part1(monkeypatch) -> None:
    monkeypatch.setenv("MAX_DAILY_VLM_CALLS", "0")
    monkeypatch.setenv("APP_PORT", "19999")
    get_settings.cache_clear()
    cfg = get_settings()
    assert cfg.max_daily_vlm_calls == 0
    assert cfg.app_port == 19999


def test_conftest_env_mutation_does_not_leak_part2() -> None:
    cfg = get_settings()
    assert cfg.max_daily_vlm_calls != 0
    assert cfg.app_port != 19999
