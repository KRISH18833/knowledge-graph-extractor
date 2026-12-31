"""Build the Wikipedia text corpus for the semiconductor history knowledge graph.

Run with::

    python -m src.corpus
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Sequence

import requests

from .config import CORPUS_DIR

logger = logging.getLogger(__name__)

API_URL = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "knowledge-graph-extractor/0.1 (student project)"
REQUEST_TIMEOUT = 30
REQUEST_DELAY = 0.5

PAGE_TITLES = [
    "Semiconductor industry",
    "Transistor",
    "Integrated circuit",
    "Moore's law",
    "Gordon Moore",
    "Robert Noyce",
    "William Shockley",
    "Shockley Semiconductor",
    "Fairchild Semiconductor",
    "Intel",
    "Jack Kilby",
    "Texas Instruments",
    "Silicon Valley",
    "TSMC",
    "Morris Chang",
    "ASML",
    "Nvidia",
    "Jensen Huang",
    "Advanced Micro Devices",
    "Samsung Electronics",
]

# A "== References ==" heading on its own line (also tolerates extra "=" or spaces).
_REFERENCES_HEADING = re.compile(
    r"^[ \t]*={2,}[ \t]*References[ \t]*={2,}[ \t]*$", re.MULTILINE
)
_MULTIPLE_BLANK_LINES = re.compile(r"\n{3,}")


def fetch_page(title: str) -> str:
    """Fetch the plain-text extract of an English Wikipedia article.

    Raises:
        requests.RequestException: if the HTTP request fails.
        ValueError: if the API returns no page, the page is missing or invalid,
            or the page has no extract text.
    """
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": 1,
        "redirects": 1,
        "format": "json",
        "titles": title,
    }
    response = requests.get(
        API_URL,
        params=params,
        headers={"User-Agent": USER_AGENT},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()

    pages = payload.get("query", {}).get("pages")
    if not pages:
        raise ValueError(
            f"Unexpected Wikipedia API response for {title!r}: no pages returned"
        )

    page = next(iter(pages.values()))
    if "invalid" in page:
        reason = page.get("invalidreason", "invalid title")
        raise ValueError(f"Invalid Wikipedia title {title!r}: {reason}")
    if "missing" in page:
        raise ValueError(f"Wikipedia page not found: {title!r}")

    extract = page.get("extract")
    if not extract or not extract.strip():
        raise ValueError(f"Wikipedia page has no extract text: {title!r}")

    return extract


def clean_text(text: str) -> str:
    """Strip the References section onward and tidy whitespace in an extract.

    * Removes the "== References ==" heading and everything after it.
    * Strips trailing whitespace from every line.
    * Collapses runs of 3 or more newlines into a single blank line (2 newlines).
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    references = _REFERENCES_HEADING.search(text)
    if references:
        text = text[: references.start()]

    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = _MULTIPLE_BLANK_LINES.sub("\n\n", text)
    return text.strip()


def title_to_filename(title: str) -> str:
    """Turn an article title into a lowercase ``.txt`` file name.

    Spaces become underscores; any other non-alphanumeric character is removed.
    """
    name = title.lower().replace(" ", "_")
    name = re.sub(r"[^a-z0-9_]", "", name)
    return f"{name}.txt"


def build_corpus(
    titles: Sequence[str] = PAGE_TITLES,
    out_dir: Path | str = CORPUS_DIR,
) -> dict[str, int]:
    """Fetch, clean and save each Wikipedia page as a ``.txt`` file.

    Pages that fail to download or clean are skipped with a logged warning so a
    single bad page does not stop the whole run.

    Returns:
        A dict mapping each successfully saved page title to its word count.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, int] = {}
    for index, title in enumerate(titles):
        if index > 0:
            time.sleep(REQUEST_DELAY)

        try:
            raw_text = fetch_page(title)
        except Exception as exc:  # noqa: BLE001 - one bad page must not stop the run
            logger.warning("Skipping %r: %s", title, exc)
            continue

        text = clean_text(raw_text)
        if not text:
            logger.warning("Skipping %r: page text is empty after cleaning", title)
            continue

        word_count = len(text.split())
        filename = title_to_filename(title)
        (out_dir / filename).write_text(text, encoding="utf-8")
        stats[title] = word_count
        logger.info("%s: %d words -> %s", title, word_count, filename)

    return stats


def write_manifest(
    stats: dict[str, int], out_dir: Path | str = CORPUS_DIR
) -> dict:
    """Write ``manifest.json`` listing each corpus file, its source title,
    word count and the total word count. Returns the manifest dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "total_words": sum(stats.values()),
        "pages": [
            {
                "file": title_to_filename(title),
                "title": title,
                "word_count": word_count,
            }
            for title, word_count in stats.items()
        ],
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def print_table(stats: dict[str, int]) -> None:
    """Print a title / word-count table followed by the total."""
    width = max((len(title) for title in stats), default=0)
    width = max(width, len("Title"))

    print(f"{'Title':<{width}}  {'Words':>6}")
    print(f"{'-' * width}  {'-' * 6}")
    for title, words in stats.items():
        print(f"{title:<{width}}  {words:>6}")
    print(f"{'-' * width}  {'-' * 6}")
    print(f"{'TOTAL':<{width}}  {sum(stats.values()):>6}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    corpus_stats = build_corpus()
    write_manifest(corpus_stats)
    print()
    print_table(corpus_stats)
