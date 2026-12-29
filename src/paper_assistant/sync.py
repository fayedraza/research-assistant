"""Orchestrate source -> extract -> chunk -> index."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone

from .chunking import CHUNKER_VERSION, chunk_pages, validate_chunk_params
from .extract import ExtractionError, extract_text, has_usable_text
from .github_source import GitHubError, PaperSource
from .index_store import IndexStore
from .models import Chunk, PaperRef

log = logging.getLogger(__name__)

Progress = Callable[[str], None]


@dataclass
class SyncReport:
    head_commit: str
    up_to_date: bool = False
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    no_text: list[str] = field(default_factory=list)       # indexed with no chunks (scanned?)
    errors: list[tuple[str, str]] = field(default_factory=list)  # extraction failed (recorded)
    fetch_failures: list[tuple[str, str]] = field(default_factory=list)  # retried next sync

    def summary(self) -> str:
        if self.up_to_date:
            return f"Index already up to date at commit {self.head_commit[:7]}."
        lines = [
            f"Synced commit {self.head_commit[:7]}: {len(self.added)} added, "
            f"{len(self.updated)} updated, {len(self.removed)} removed, {self.unchanged} unchanged."
        ]
        for path in self.no_text:
            lines.append(f"  warning: no extractable text (scanned PDF?): {path}")
        for path, msg in self.errors:
            lines.append(f"  error: could not extract {path}: {msg}")
        for path, msg in self.fetch_failures:
            lines.append(f"  error: could not download {path}: {msg} (will retry next sync)")
        return "\n".join(lines)


def sync_papers(
    source: PaperSource,
    store: IndexStore,
    *,
    chunk_chars: int,
    chunk_overlap: int,
    force: bool = False,
    progress: Progress | None = None,
) -> SyncReport:
    """Bring the local index in line with the source's head commit.

    Raises GitHubError for fatal problems (bad token, no access, rate limit,
    repo/branch not found). A single file that fails is reported and skipped.
    """
    validate_chunk_params(chunk_chars, chunk_overlap)
    params = f"chars={chunk_chars};overlap={chunk_overlap};chunker={CHUNKER_VERSION}"
    source_id = getattr(source, "source_id", "") or ""

    reindex_all = (
        force
        or store.get_meta("chunk_params") != params
        or store.get_meta("source_id") != source_id
    )

    head = source.head_commit()
    report = SyncReport(head_commit=head)
    if not reindex_all and store.get_meta("last_commit_sha") == head:
        report.up_to_date = True
        return report

    refs = source.list_papers(head)
    known = store.known_blobs()
    current = {r.path for r in refs}

    for path in sorted(set(known) - current):
        store.delete_paper(path)
        report.removed.append(path)
        _say(progress, f"Removed {path}")

    for ref in refs:
        previous = known.get(ref.path)
        if previous == ref.blob_sha and not reindex_all:
            report.unchanged += 1
            continue

        _say(progress, f"Indexing {ref.path}")
        try:
            data = source.fetch(ref)
        except GitHubError as exc:
            if exc.fatal:
                raise
            log.warning("Could not download %s: %s", ref.path, exc)
            report.fetch_failures.append((ref.path, str(exc)))
            continue

        status, chunks, pages, error = _process(ref, data, chunk_chars, chunk_overlap)
        store.replace_paper(ref, chunks, status, pages=pages)

        (report.added if previous is None else report.updated).append(ref.path)
        if status == "no_text":
            report.no_text.append(ref.path)
            log.warning("No extractable text in %s (scanned PDF? OCR is not supported)", ref.path)
        elif status == "error":
            report.errors.append((ref.path, error or "unknown error"))
            log.warning("Could not extract %s: %s", ref.path, error)

    store.set_meta("last_sync_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    if not report.fetch_failures:
        # Only mark the commit as done when every changed file was downloaded,
        # otherwise the early "nothing changed" exit would hide the failures.
        store.set_meta("last_commit_sha", head)
        store.set_meta("chunk_params", params)
        store.set_meta("source_id", source_id)
    return report


def _process(
    ref: PaperRef, data: bytes, chunk_chars: int, chunk_overlap: int
) -> tuple[str, list[Chunk], int | None, str | None]:
    """Return (status, chunks, page_count, error_message)."""
    try:
        pages = extract_text(ref.path, data)
    except ExtractionError as exc:
        return "error", [], None, str(exc)
    except Exception as exc:  # never let one bad file abort the whole sync
        log.exception("Unexpected failure extracting %s", ref.path)
        return "error", [], None, f"unexpected: {exc}"

    page_count = sum(1 for p in pages if p.page is not None) or None
    if not has_usable_text(pages):
        return "no_text", [], page_count, None
    chunks = chunk_pages(ref.path, pages, chunk_chars=chunk_chars, overlap=chunk_overlap)
    if not chunks:
        return "no_text", [], page_count, None
    return "ok", chunks, page_count, None


def _say(progress: Progress | None, message: str) -> None:
    if progress is not None:
        progress(message)
