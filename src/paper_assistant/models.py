"""Dataclasses shared across modules (see the architecture plan, section 2)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PaperRef:
    """One paper file in the source repo, pinned to the commit it was listed at."""

    path: str
    blob_sha: str
    size: int
    commit_sha: str


@dataclass
class PageText:
    """Extracted text of one PDF page (1-based), or of a whole .md/.txt file (page=None)."""

    page: int | None
    text: str


@dataclass
class Chunk:
    """A searchable passage. Never spans more than one page."""

    paper_path: str
    page: int | None
    ordinal: int
    text: str


@dataclass
class Hit:
    """A search result. `score` is -bm25, so higher means more relevant."""

    chunk_id: int
    chunk: Chunk
    commit_sha: str
    score: float


@dataclass
class IndexedPaper:
    """A row of the `papers` table, with its chunk count (for `papers` / `status`)."""

    path: str
    blob_sha: str
    commit_sha: str
    size: int
    pages: int | None
    status: str  # "ok" | "no_text" | "error"
    indexed_at: str
    chunk_count: int


@dataclass
class Citation:
    n: int
    paper_path: str
    page: int | None
    commit_sha: str
    quote: str
    url: str


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    uncited: bool


@dataclass
class PolicyDecision:
    category: str
    allowed: bool
    reason: str
