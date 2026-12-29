"""Turn a question into an FTS5 query, rank with BM25, and keep the results varied."""
from __future__ import annotations

import re
from typing import Any

from .index_store import IndexStore
from .models import Hit

MAX_QUERY_TERMS = 24
CANDIDATE_FACTOR = 6     # pool = top_k * factor before the per-paper cap
MIN_CANDIDATES = 40

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

# Function words, question words and request words that would match every passage.
STOPWORDS = frozenset(
    """
    a about above after again against all also am an and any are as at be because been
    before being below between both but by can could did do does doing done down during
    each few for from further had has have having he her here hers him his how i if in
    into is it its itself just me more most my myself no nor not of off on once only or
    other our ours out over own same she should so some such than that the their theirs
    them then there these they this those through to too under until up very was we were
    what when where which while who whom why will with would you your yours
    please tell explain explains describe describes discuss discusses discussed summarize
    summarise summary give show find list say says said mean means meant according
    paper papers article articles document documents text study studies work works
    author authors use used using way ways thing things kind something anything
    help understand know want need like make many much one ones get got let
    """.split()
)


def query_terms(question: str) -> list[str]:
    """Content terms of the question, lowercased, de-duplicated, in order."""
    terms: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall((question or "").lower()):
        tok = tok.strip("_")
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) < 2 and not tok.isdigit():
            continue
        if tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return terms


def _quote(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


def build_fts_query(question: str) -> str:
    """An FTS5 MATCH string like '"term1" OR "term2"', or '' if nothing is searchable."""
    return " OR ".join(_quote(t) for t in query_terms(question))


def cap_per_paper(hits: list[Hit], top_k: int, max_per_paper: int) -> list[Hit]:
    """Keep ranking order, at most `max_per_paper` per paper (<= 0 means no cap)."""
    out: list[Hit] = []
    counts: dict[str, int] = {}
    for hit in hits:
        path = hit.chunk.paper_path
        if max_per_paper > 0 and counts.get(path, 0) >= max_per_paper:
            continue
        counts[path] = counts.get(path, 0) + 1
        out.append(hit)
        if len(out) >= top_k:
            break
    return out


def retrieve(
    store: IndexStore,
    question: str,
    *,
    top_k: int = 8,
    max_per_paper: int = 3,
    path_filter: str | None = None,
) -> list[Hit]:
    """Best-first passages for the question; empty if nothing matches."""
    if top_k <= 0:
        return []
    fts_query = build_fts_query(question)
    if not fts_query:
        return []
    pool_size = max(top_k * CANDIDATE_FACTOR, MIN_CANDIDATES)
    pool = store.search(fts_query, limit=pool_size, path_filter=path_filter or None)
    return cap_per_paper(pool, top_k, max_per_paper)


def retrieve_from_settings(
    store: IndexStore, question: str, settings: Any, path_filter: str | None = None
) -> list[Hit]:
    return retrieve(
        store,
        question,
        top_k=int(getattr(settings, "top_k", 8) or 8),
        max_per_paper=int(getattr(settings, "max_per_paper", 3) or 0),
        path_filter=path_filter,
    )
