"""Central configuration: environment variables and project paths."""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root is the parent of the src/ directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load variables from .env at the project root, if the file exists.
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_MODEL = "gemini-3.8-flash"

# Environment variables (None when unset; no error is raised at import time).
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL

# Project directories, resolved relative to the project root.
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
OUTPUT_DIR = PROJECT_ROOT / "output"
RESULTS_DIR = PROJECT_ROOT / "results"


def get_api_key() -> str:
    """Return the Gemini API key or raise a clear error if it is missing."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Copy .env.example to .env and add your API key."
        )
    return api_key.strip()
