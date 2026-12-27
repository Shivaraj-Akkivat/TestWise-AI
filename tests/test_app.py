"""Smoke test for the Streamlit app module.

Verifies the app's imports and helper resolve without errors. It does
NOT launch the UI or call the API - Streamlit runs top-to-bottom on
import, so we only check the pieces that are safe to test.
"""

from pathlib import Path


def test_app_file_exists():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    assert app_path.exists(), "app.py should exist"


def test_rag_helpers_importable():
    # The functions the app depends on must be importable.
    from src.rag import build_index, get_retriever, generate_answer
    from src.evaluation import evaluate_one
    from src.config import get_api_key
    assert callable(build_index)
    assert callable(evaluate_one)