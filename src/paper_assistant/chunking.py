"""Split page text into overlapping passages that never cross a page boundary."""
from __future__ import annotations

import re
from collections.abc import Iterable, Iterator

from .models import Chunk, PageText

# Bump when the splitting rules change, so `sync` re-indexes everything.
CHUNKER_VERSION = "1"
MIN_CHUNK_CHARS = 200

_PARA_RE = re.compile(r"\n\s*\n")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WS_RE = re.compile(r"\s+")


def validate_chunk_params(chunk_chars: int, overlap: int) -> None:
    if chunk_chars < MIN_CHUNK_CHARS:
        raise ValueError(f"CHUNK_CHARS must be at least {MIN_CHUNK_CHARS}, got {chunk_chars}")
    if overlap < 0 or overlap > chunk_chars // 2:
        raise ValueError(
            f"CHUNK_OVERLAP must be between 0 and half of CHUNK_CHARS ({chunk_chars // 2}), got {overlap}"
        )


def chunk_pages(
    paper_path: str,
    pages: Iterable[PageText],
    chunk_chars: int = 1200,
    overlap: int = 200,
) -> list[Chunk]:
    validate_chunk_params(chunk_chars, overlap)
    chunks: list[Chunk] = []
    ordinal = 0
    for page in pages:
        for text in chunk_text(page.text, chunk_chars, overlap):
            chunks.append(Chunk(paper_path=paper_path, page=page.page, ordinal=ordinal, text=text))
            ordinal += 1
    return chunks


def chunk_text(text: str, chunk_chars: int, overlap: int) -> list[str]:
    """Greedy packing of paragraph/sentence units; every result is <= chunk_chars."""
    max_unit = chunk_chars - overlap - 1  # room for the overlap tail plus a space
    out: list[str] = []
    cur = ""
    for unit, sep in _units(text, max_unit):
        if not cur:
            cur = unit
            continue
        candidate = cur + sep + unit
        if len(candidate) <= chunk_chars:
            cur = candidate
        else:
            out.append(cur)
            tail = _tail(cur, overlap)
            cur = f"{tail} {unit}" if tail else unit
    if cur:
        out.append(cur)
    return out


def _units(text: str, max_len: int) -> Iterator[tuple[str, str]]:
    """Yield (unit, separator-before-it). Paragraph starts get a blank-line separator."""
    for para in _PARA_RE.split(text):
        para = _WS_RE.sub(" ", para).strip()
        if not para:
            continue
        pieces = [para] if len(para) <= max_len else _split_long(para, max_len)
        sep = "\n\n"
        for piece in pieces:
            yield piece, sep
            sep = " "


def _split_long(para: str, max_len: int) -> list[str]:
    out: list[str] = []
    for sent in _SENT_RE.split(para):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) <= max_len:
            out.append(sent)
        else:
            out.extend(_hard_split(sent, max_len))
    return out


def _hard_split(text: str, max_len: int) -> list[str]:
    out: list[str] = []
    cur = ""
    for word in text.split(" "):
        while len(word) > max_len:
            if cur:
                out.append(cur)
                cur = ""
            out.append(word[:max_len])
            word = word[max_len:]
        if not word:
            continue
        if not cur:
            cur = word
        elif len(cur) + 1 + len(word) <= max_len:
            cur += " " + word
        else:
            out.append(cur)
            cur = word
    if cur:
        out.append(cur)
    return out


def _tail(text: str, n: int) -> str:
    """Last <= n characters of text, starting at a word boundary."""
    if n <= 0:
        return ""
    if len(text) <= n:
        return text
    tail = text[-n:]
    space = tail.find(" ")
    return tail[space + 1:] if space != -1 else ""
