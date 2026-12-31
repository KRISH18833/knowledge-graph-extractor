"""Tests for src.config."""

import importlib

import pytest

from src import config


def test_default_model(monkeypatch):
    """GEMINI_MODEL falls back to the default when it is not configured."""
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    # Ignore any local .env so the fallback is actually exercised.
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: False)

    reloaded = importlib.reload(config)

    assert reloaded.DEFAULT_MODEL == "gemini-3.8-flash"
    assert reloaded.GEMINI_MODEL == "gemini-3.8-flash"


def test_get_api_key_raises_when_unset(monkeypatch):
    """get_api_key() raises a clear error when GEMINI_API_KEY is missing."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        config.get_api_key()
