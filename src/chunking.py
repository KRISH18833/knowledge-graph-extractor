"""Split long documents into overlapping chunks for LLM extraction.

Text is split on paragraph boundaries (``"\\n\\n"``) and paragraphs are packed
into chunks of at most ``max_chars`` new content. A paragraph longer than
``max_chars`` is split on sentence boundaries first (and, as a last resort, a
single sentence longer than ``max_chars`` is split on word boundaries).

Each chunk after the first starts with the tail of the previous chunk so that
relations spanning a boundary are still visible to the model. The overlap is
adjusted forward to a word boundary, so no word is ever cut in half, and the
separator between overlap and new content counts toward the overlap budget.
As a result every chunk is at most ``max_chars + overlap`` characters long.
"""

import re

PARAGRAPH_SEP = "\n\n"
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")
_SENTENCE_JOIN = " "


def _split_long_sentence(sentence: str, limit: int) -> list[str]:
    """Pack the words of an oversized sentence into pieces <= limit.

    A single word longer than ``limit`` is kept whole in its own piece, because
    words must never be split.
    """
    pieces: list[str] = []
    current = ""
    for word in sentence.split():
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= limit:
            current = f"{current} {word}"
        else:
            pieces.append(current)
            current = word
    if current:
        pieces.append(current)
    return pieces


def _split_paragraph(paragraph: str, limit: int) -> list[str]:
    """Split an oversized paragraph at sentence boundaries into pieces <= limit."""
    sentences = [s for s in _SENTENCE_BREAK.split(paragraph.strip()) if s]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if len(sentence) > limit:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(_split_long_sentence(sentence, limit))
        elif not current:
            current = sentence
        elif len(current) + len(_SENTENCE_JOIN) + len(sentence) <= limit:
            current = f"{current}{_SENTENCE_JOIN}{sentence}"
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _split_into_units(text: str, max_chars: int) -> list[str]:
    """Return paragraphs, splitting any paragraph longer than ``max_chars``."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    units: list[str] = []
    for paragraph in text.split(PARAGRAPH_SEP):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= max_chars:
            units.append(paragraph)
        else:
            units.extend(_split_paragraph(paragraph, max_chars))
    return units


def _overlap_tail(text: str, limit: int) -> str:
    """Return up to ``limit`` trailing characters of ``text``, starting at a word.

    The cut is moved forward past the partial word it landed in, so the result
    is a suffix of ``text`` that never starts inside a word.
    """
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text.strip()
    tail = text[-limit:]
    match = re.search(r"\s+", tail)
    if match is None:
        # The tail is a single unbroken token (e.g. a huge URL); carrying it
        # would start the next chunk mid-word, so skip the overlap instead.
        return ""
    return tail[match.end():].strip()


def chunk_text(text: str, max_chars: int = 6000, overlap: int = 500) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` new content.

    Paragraphs are packed in order until adding the next one would exceed
    ``max_chars``. Oversized paragraphs are split at sentence boundaries. Every
    chunk after the first begins with up to ``overlap`` characters copied from
    the end of the previous chunk (the separator is included in that budget),
    so chunks are at most ``max_chars + overlap`` characters long.

    Args:
        text: The document text.
        max_chars: Maximum amount of new text in a chunk (must be positive).
        overlap: Approximate number of characters carried over from the previous
            chunk (must be non-negative).

    Returns:
        A list of non-empty chunks in document order.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if overlap < 0:
        raise ValueError("overlap must be non-negative")

    units = _split_into_units(text, max_chars)
    if not units:
        return []

    # Leave one character of the overlap budget for the newline that separates
    # the copied tail from the new content, keeping chunks <= max_chars + overlap.
    tail_limit = max(overlap - 1, 0) if overlap > 0 else 0
    chunks: list[str] = []
    prefix = ""
    index = 0
    while index < len(units):
        parts: list[str] = []
        core_len = 0
        while index < len(units):
            unit = units[index]
            candidate_len = len(unit) if not parts else core_len + 2 + len(unit)
            total_len = candidate_len + (len(prefix) + 1 if prefix else 0)
            if parts and (candidate_len > max_chars or total_len > max_chars + overlap):
                break
            parts.append(unit)
            core_len = candidate_len
            index += 1
        core = PARAGRAPH_SEP.join(parts)
        chunk = f"{prefix}\n{core}" if prefix else core
        chunks.append(chunk)
        prefix = _overlap_tail(chunk, tail_limit)

    return chunks
