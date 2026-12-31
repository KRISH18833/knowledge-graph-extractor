"""Smoke-test the extraction prompt on one corpus page.

This is a single-page experiment for the schema and prompt, not the full
pipeline. Run with::

    python -m src.sample_extract
"""

import json
from pathlib import Path

from google import genai
from google.genai import types

from . import config
from .prompts import EXTRACTION_PROMPT
from .schema import validate_extraction

SAMPLE_CHARS = 3000
RAW_OUTPUT = config.OUTPUT_DIR / "sample_raw.json"
VALIDATED_OUTPUT = config.OUTPUT_DIR / "sample_validated.json"


def pick_sample_file(corpus_dir: Path | str = config.CORPUS_DIR) -> Path:
    """Return ``gordon_moore.txt``, or the first ``.txt`` file in the corpus."""
    corpus_dir = Path(corpus_dir)
    preferred = corpus_dir / "gordon_moore.txt"
    if preferred.is_file():
        return preferred

    candidates = sorted(corpus_dir.glob("*.txt"))
    if not candidates:
        raise FileNotFoundError(
            f"No .txt files found in {corpus_dir}. Run 'python -m src.corpus' first."
        )
    return candidates[0]


def load_sample_text(path: Path, limit: int = SAMPLE_CHARS) -> str:
    """Read a corpus file and return its first ``limit`` characters."""
    return path.read_text(encoding="utf-8")[:limit]


def request_extraction(text: str) -> str:
    """Send the extraction prompt and text to Gemini; return the raw reply text."""
    client = genai.Client(api_key=config.get_api_key())
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=EXTRACTION_PROMPT.format(text=text),
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    raw_text = response.text
    if not raw_text or not raw_text.strip():
        raise RuntimeError("Gemini returned an empty response")
    return raw_text


def _raw_count(parsed: object, key: str) -> int:
    if isinstance(parsed, dict) and isinstance(parsed.get(key), list):
        return len(parsed[key])
    return 0


def main() -> None:
    sample_path = pick_sample_file()
    sample_text = load_sample_text(sample_path)
    print(f"Sample page: {sample_path} ({len(sample_text)} characters sent)")

    # 1. Call Gemini and keep the raw response exactly as received.
    raw_text = request_extraction(sample_text)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_OUTPUT.write_text(raw_text, encoding="utf-8")

    # 2. Parse and validate.
    parsed = json.loads(raw_text)
    validated, reasons = validate_extraction(parsed)
    VALIDATED_OUTPUT.write_text(
        json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 3. Report before/after counts and what validation dropped.
    print(f"Raw response saved to:      {RAW_OUTPUT}")
    print(f"Validated result saved to:  {VALIDATED_OUTPUT}")
    print()
    print(
        f"Entities:  {_raw_count(parsed, 'entities')} before validation -> "
        f"{len(validated['entities'])} after"
    )
    print(
        f"Relations: {_raw_count(parsed, 'relations')} before validation -> "
        f"{len(validated['relations'])} after"
    )
    print()
    if reasons:
        print(f"Dropped items ({len(reasons)}):")
        for reason in reasons:
            print(f"  - {reason}")
    else:
        print("Dropped items: none")


if __name__ == "__main__":
    main()
