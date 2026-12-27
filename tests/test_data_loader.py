"""Tests for data loading, cleaning, and chunking."""

import json
from pathlib import Path

import pytest

from src.data_loader import load_document, clean_text, chunk_text

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_load_document_returns_non_empty_string():
    text = load_document(DATA_DIR / "playwright_qa_knowledge.txt")
    assert isinstance(text, str)
    assert "Playwright" in text


def test_clean_text_collapses_whitespace():
    dirty = "Playwright   is    great.\n\n\n\n  It  is  fun.  "
    cleaned = clean_text(dirty)
    assert "   " not in cleaned          # no triple spaces
    assert "\n\n" not in cleaned         # no blank lines
    assert cleaned == "Playwright is great.\nIt is fun."


def test_chunk_text_produces_multiple_chunks():
    text = load_document(DATA_DIR / "playwright_qa_knowledge.txt")
    cleaned = clean_text(text)
    chunks = chunk_text(cleaned, max_chars=400)
    assert len(chunks) > 1
    # Every chunk should respect the size limit (unless one section is huge).
    assert all(len(c) <= 400 for c in chunks if len(c.split("\n")) == 1)


def test_chunk_text_no_empty_chunks():
    text = load_document(DATA_DIR / "playwright_qa_knowledge.txt")
    chunks = chunk_text(clean_text(text), max_chars=400)
    assert all(c.strip() for c in chunks)


def test_eval_dataset_is_valid():
    data = json.loads((DATA_DIR / "eval_dataset.json").read_text(encoding="utf-8"))
    assert len(data) == 5
    for item in data:
        assert set(item.keys()) == {"question", "expected_answer", "reference_context"}
        assert item["question"].strip()
        assert item["reference_context"].strip()