"""Tests for the RAG module.

The live tests call Gemini and need your API key + network. They are
skipped automatically unless TESTWISE_LIVE=1 is set, so normal test runs
stay fast and free.
"""

import os
from pathlib import Path

import pytest

from src.rag import build_index, get_retriever, generate_answer, extract_text
from src.data_loader import load_document, clean_text, chunk_text


def test_extract_text_handles_both_formats():
    # Plain string (older models).
    assert extract_text("Microsoft") == "Microsoft"
    # List of text blocks (newer models).
    blocks = [{"type": "text", "text": "Microsoft"}]
    assert extract_text(blocks) == "Microsoft"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DOC = DATA_DIR / "playwright_qa_knowledge.txt"

LIVE = os.getenv("TESTWISE_LIVE") == "1"
live_only = pytest.mark.skipif(not LIVE, reason="set TESTWISE_LIVE=1 to run live")


def test_chunks_ready_for_embedding():
    # Pre-flight: the data pipeline produces chunks we can embed.
    text = clean_text(load_document(DOC))
    chunks = chunk_text(text, max_chars=400)
    assert len(chunks) > 1
    assert all(c.strip() for c in chunks)


@live_only
def test_build_and_retrieve_live(tmp_path):
    store = build_index(DOC, persist_dir=str(tmp_path / "chroma"),
                        collection="test")
    retriever = store.as_retriever(search_kwargs={"k": 3})
    results = retriever.invoke("What locators does Playwright recommend?")
    assert len(results) > 0
    # Retrieved text should mention locators.
    blob = " ".join(r.page_content for r in results).lower()
    assert "locator" in blob


@live_only
def test_generate_answer_live():
    store = build_index(DOC, persist_dir="chroma_db", collection="testwise_qa")
    retriever = store.as_retriever(search_kwargs={"k": 3})
    ctx = [r.page_content for r in retriever.invoke("Who makes Playwright?")]
    answer = generate_answer("Who makes Playwright?", ctx)
    assert "Microsoft" in answer