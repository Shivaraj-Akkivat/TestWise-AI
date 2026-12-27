"""Tests for the config module."""

import pytest
from src.config import get_api_key


def test_api_key_missing_raises_clear_error(monkeypatch):
    # Remove the key to simulate it not being set.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        get_api_key()


def test_api_key_returns_value(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-test")
    assert get_api_key() == "fake-key-for-test"


def test_api_key_placeholder_raises(monkeypatch):
    # The example template value should be treated as "not set".
    monkeypatch.setenv("GOOGLE_API_KEY", "your_api_key_here")
    with pytest.raises(ValueError):
        get_api_key()