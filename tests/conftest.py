from __future__ import annotations

import pytest

from app.config import get_settings
from app.hub.registry import clear_registry_cache


@pytest.fixture(autouse=True)
def _isolate_process_caches():
    """Prevent lru_cache / registry cache mutations from leaking across pytest cases.

    Because autouse fixtures wrap explicit function-scoped fixtures like
    ``monkeypatch``, teardown runs *after* monkeypatch restores environment
    variables, ensuring subsequent tests always observe a clean cache.
    """
    get_settings.cache_clear()
    clear_registry_cache()
    try:
        yield
    finally:
        get_settings.cache_clear()
        clear_registry_cache()
