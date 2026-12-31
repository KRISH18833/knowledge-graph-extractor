"""Tests for src.corpus."""

import pytest

from src.corpus import (
    build_corpus,
    clean_text,
    title_to_filename,
    write_manifest,
)

MIN_CORPUS_WORDS = 3000


def test_clean_text_strips_references_and_collapses_blank_lines():
    raw = (
        "The transistor was invented at Bell Labs in 1947.   \n"
        "\n\n\n"
        "It replaced the vacuum tube.\t\n"
        "\n\n\n\n"
        "== See also ==\n"
        "Semiconductor device\n"
        "\n\n"
        "== References ==\n"
        "Riordan, Michael (1998). Crystal Fire.\n"
        "\n\n\n"
        "== External links ==\n"
        "https://example.com\n"
    )

    cleaned = clean_text(raw)

    assert cleaned == (
        "The transistor was invented at Bell Labs in 1947.\n"
        "\n"
        "It replaced the vacuum tube.\n"
        "\n"
        "== See also ==\n"
        "Semiconductor device"
    )
    assert "References" not in cleaned
    assert "External links" not in cleaned
    assert "\n\n\n" not in cleaned
    assert all(line == line.rstrip() for line in cleaned.splitlines())


def test_clean_text_without_references_only_tidies_whitespace():
    raw = "  Line one   \r\n\r\n\r\n\r\nLine two\t\r\n\r\n"

    assert clean_text(raw) == "Line one\n\nLine two"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Semiconductor industry", "semiconductor_industry.txt"),
        ("Moore's law", "moores_law.txt"),
        ("TSMC", "tsmc.txt"),
        ("AT&T Inc.", "att_inc.txt"),
        ("Nvidia", "nvidia.txt"),
    ],
)
def test_title_to_filename(title, expected):
    assert title_to_filename(title) == expected


@pytest.mark.network
def test_build_corpus_meets_minimum_size(tmp_path):
    """Live test (deselected by default; run with ``pytest -m network``)."""
    stats = build_corpus(out_dir=tmp_path)

    total_words = sum(stats.values())
    assert total_words >= MIN_CORPUS_WORDS, (
        f"corpus has only {total_words} words; add more pages to PAGE_TITLES"
    )

    for title, words in stats.items():
        path = tmp_path / title_to_filename(title)
        assert path.is_file()
        assert len(path.read_text(encoding="utf-8").split()) == words

    manifest = write_manifest(stats, out_dir=tmp_path)
    assert manifest["total_words"] == total_words
    assert (tmp_path / "manifest.json").is_file()
