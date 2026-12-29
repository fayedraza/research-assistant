"""Turn downloaded file bytes into page-numbered text."""
from __future__ import annotations

import io
import logging
import re

from .models import PageText

log = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".pdf", ".md", ".txt")
# A PDF averaging fewer letters/digits per page than this is treated as scanned.
MIN_ALNUM_PER_PAGE = 40


class ExtractionError(Exception):
    """The file could not be turned into text (corrupt, encrypted, unsupported)."""


def extract_text(path: str, data: bytes) -> list[PageText]:
    lower = path.lower()
    if lower.endswith(".pdf"):
        return extract_pdf(data)
    if lower.endswith((".md", ".txt")):
        return [PageText(page=None, text=clean_text(decode_text(data)))]
    raise ExtractionError(f"Unsupported file type: {path}")


def decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


def extract_pdf(data: bytes) -> list[PageText]:
    from pypdf import PdfReader  # imported here so .md/.txt work without loading pypdf

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                ok = reader.decrypt("")
            except Exception as exc:  # e.g. AES needs the optional 'cryptography' package
                raise ExtractionError(f"PDF is encrypted and could not be opened: {exc}") from exc
            if not ok:
                raise ExtractionError("PDF is password-protected")
        pages: list[PageText] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                raw = page.extract_text() or ""
            except Exception as exc:
                log.warning("Could not extract text from page %d: %s", number, exc)
                raw = ""
            pages.append(PageText(page=number, text=clean_text(raw)))
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF: {exc}") from exc
    return pages


def clean_text(text: str) -> str:
    """Normalise whitespace, keep paragraph breaks, rejoin words hyphenated at line ends."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t\f\v\u00a0]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def has_usable_text(pages: list[PageText], min_per_page: int = MIN_ALNUM_PER_PAGE) -> bool:
    """False for scanned PDFs (and near-empty files), which need OCR (not in v1)."""
    if not pages:
        return False
    alnum = sum(sum(ch.isalnum() for ch in p.text) for p in pages)
    return alnum >= min_per_page * len(pages)
