"""Tests for src.chunking (no network)."""

import re

from src.chunking import chunk_text


def _shared_overlap(previous: str, following: str, max_overlap: int) -> int:
    """Length of the longest suffix of previous that starts following."""
    for length in range(min(max_overlap, len(previous), len(following)), 0, -1):
        if following.startswith(previous[-length:]):
            return length
    return 0


def test_short_text_returns_a_single_chunk():
    text = "The transistor was invented at Bell Labs in 1947."

    assert chunk_text(text) == [text]


def test_short_multi_paragraph_text_returns_one_unchanged_chunk():
    text = "First paragraph about Intel.\n\nSecond paragraph about Nvidia."

    assert chunk_text(text) == [text]


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("  \n\n \n\n ") == []


def test_long_text_chunks_are_not_longer_than_max_chars_plus_overlap():
    max_chars, overlap = 600, 100
    paragraph = " ".join(["Chip designers improved lithography every year."] * 5)
    paragraphs = [f"Paragraph {index}: {paragraph}" for index in range(30)]
    text = "\n\n".join(paragraphs)

    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

    assert len(chunks) > 5
    for chunk in chunks:
        assert len(chunk) <= max_chars + overlap
    assert chunks[0].startswith(paragraphs[0])
    assert paragraphs[-1] in chunks[-1]
    # Paragraphs that fit are kept whole somewhere in the output.
    for paragraph in paragraphs:
        assert any(paragraph in chunk for chunk in chunks)
    # The first chunk carries no overlap and stays within max_chars.
    assert len(chunks[0]) <= max_chars


def test_consecutive_chunks_share_the_overlap_region():
    max_chars, overlap = 600, 100
    paragraph = " ".join(["Firms built fabs and hired engineers."] * 5)
    text = "\n\n".join([paragraph] * 30)

    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

    assert len(chunks) > 2
    for previous, following in zip(chunks, chunks[1:]):
        shared = _shared_overlap(previous, following, overlap)
        # The overlap is aligned to a word boundary, so at most the partial
        # word at the cut (plus the separator) is given up.
        assert shared >= overlap - 20, (shared, previous[-overlap:], following[:overlap])
        assert following.startswith(previous[-shared:])


def test_single_long_paragraph_is_split_at_sentence_boundaries():
    sentences = [
        f"Sentence {index:02d} describes how semiconductor firms scaled production."
        for index in range(1, 31)
    ]
    paragraph = " ".join(sentences)
    max_chars, overlap = 300, 40
    assert len(paragraph) > max_chars * 2

    chunks = chunk_text(paragraph, max_chars=max_chars, overlap=overlap)

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk) <= max_chars + overlap
    # Every sentence survives intact somewhere in the chunks.
    for sentence in sentences:
        assert any(sentence in chunk for chunk in chunks), sentence
    assert chunks[0].startswith(sentences[0])
    assert chunks[0].endswith(".")
    # The new content of every later chunk starts and ends on sentence bounds.
    for previous, following in zip(chunks, chunks[1:]):
        shared = _shared_overlap(previous, following, overlap)
        assert shared > 0
        new_content = following[shared:].lstrip("\n ")
        assert any(new_content.startswith(sentence) for sentence in sentences)
        assert new_content.endswith(".")


def test_chunks_never_split_inside_a_word():
    max_chars, overlap = 350, 60
    paragraph = " ".join(["Extraordinary semiconductor manufacturing requires precision."] * 12)
    text = "\n\n".join([paragraph, paragraph])
    vocabulary = set(re.findall(r"[A-Za-z0-9]+", text))

    chunks = chunk_text(text, max_chars=max_chars, overlap=overlap)

    assert len(chunks) > 2
    for chunk in chunks:
        chunk_words = set(re.findall(r"[A-Za-z0-9]+", chunk))
        # No token in a chunk is a fragment of a real word.
        assert chunk_words <= vocabulary, chunk_words - vocabulary
        assert len(chunk) <= max_chars + overlap


def test_very_long_sentence_is_split_on_word_boundaries():
    sentence = " ".join(["word"] * 120) + "."
    chunks = chunk_text(sentence, max_chars=100, overlap=20)

    assert len(chunks) > 5
    for chunk in chunks:
        assert len(chunk) <= 120
        assert set(chunk.replace("\n", " ").split()) <= {"word", "word."}
