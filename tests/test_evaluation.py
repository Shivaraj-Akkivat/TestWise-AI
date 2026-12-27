"""Tests for the evaluation module.

The live test runs DeepEval (LLM-as-a-Judge) and needs your API key.
It is skipped unless TESTWISE_LIVE=1 is set, so normal runs stay free.
"""

import os
from pathlib import Path

import pytest

from src.evaluation import evaluate_one

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

LIVE = os.getenv("TESTWISE_LIVE") == "1"
live_only = pytest.mark.skipif(not LIVE, reason="set TESTWISE_LIVE=1 to run live")


@live_only
def test_evaluate_one_scores_a_question():
    result = evaluate_one("Who makes Playwright?")
    assert result["answer"].strip() != ""
    # Scores are floats between 0 and 1.
    assert 0.0 <= result["answer_relevancy"] <= 1.0
    assert 0.0 <= result["faithfulness"] <= 1.0
    print(f"\nAnswer: {result['answer']}")
    print(f"Answer Relevancy: {result['answer_relevancy']}")
    print(f"Faithfulness: {result['faithfulness']}")