import pytest

from paper_assistant.chunking import chunk_pages, chunk_text, validate_chunk_params
from paper_assistant.models import PageText


def _sentences(n: int, prefix: str = "Sentence") -> str:
    return " ".join(f"{prefix} number {i} describes the attention mechanism in detail." for i in range(n))


def test_chunks_respect_size_limit_and_never_cross_pages():
    pages = [PageText(page=1, text=_sentences(60, "Alpha")), PageText(page=2, text=_sentences(60, "Beta"))]
    chunks = chunk_pages("p.pdf", pages, chunk_chars=500, overlap=100)
    assert len(chunks) > 4
    assert all(len(c.text) <= 500 for c in chunks)
    for c in chunks:
        if c.page == 1:
            assert "Beta" not in c.text
        else:
            assert "Alpha" not in c.text
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_consecutive_chunks_overlap():
    parts = chunk_text(_sentences(40), chunk_chars=400, overlap=120)
    assert len(parts) >= 2
    for prev, nxt in zip(parts, parts[1:]):
        assert nxt[:30] in prev


def test_paragraph_breaks_are_preferred():
    text = "First paragraph is short.\n\nSecond paragraph is also short."
    assert chunk_text(text, chunk_chars=300, overlap=50) == [
        "First paragraph is short.\n\nSecond paragraph is also short."
    ]


def test_giant_token_is_hard_split():
    parts = chunk_text("x" * 2000, chunk_chars=300, overlap=50)
    assert all(len(p) <= 300 for p in parts)
    assert "".join(p.replace(" ", "") for p in parts).count("x") >= 2000


def test_empty_pages_produce_no_chunks():
    assert chunk_pages("p.pdf", [PageText(page=1, text="   ")]) == []


@pytest.mark.parametrize("chars,overlap", [(100, 10), (1000, -1), (1000, 600)])
def test_invalid_params(chars, overlap):
    with pytest.raises(ValueError):
        validate_chunk_params(chars, overlap)
