"""Configuration loader for TestWise AI.

WHY: Keeps secrets out of code. The API key lives in the .env file,
which .gitignore protects. This module reads it safely at runtime.
"""

import os
from dotenv import load_dotenv

# Read variables from the .env file into the environment.
load_dotenv()


def get_api_key() -> str:
    """Return the Gemini API key.

    Raises a clear error if the key is missing, so you know exactly
    what to fix instead of getting a confusing failure later.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is not set. "
            "Copy .env.example to .env and add your real key."
        )
    return api_key