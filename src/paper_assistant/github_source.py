"""Read papers from a GitHub repo through the REST API.

Endpoints used:
- GET /repos/{owner}/{repo}/commits/{branch}             -> head commit sha
- GET /repos/{owner}/{repo}/git/trees/{sha}?recursive=1   -> every file in the repo
- GET /repos/{owner}/{repo}/git/blobs/{sha}  (raw media)  -> file bytes (up to ~100 MB)

Only read access is needed: a fine-grained token with "Contents: Read-only",
or no token at all for a public repo.
"""
from __future__ import annotations

import base64
import hashlib
import logging
from typing import Protocol
from urllib.parse import quote

import httpx

from .models import PaperRef

log = logging.getLogger(__name__)

DEFAULT_API_ROOT = "https://api.github.com"
API_VERSION = "2022-11-28"
RAW_MEDIA_TYPE = "application/vnd.github.raw+json"
PAPER_EXTENSIONS = (".pdf", ".md", ".txt")
_SYMLINK_MODE = "120000"


class GitHubError(RuntimeError):
    """A GitHub request failed.

    `fatal` is True when retrying other files is pointless (bad token, no
    access, rate limit), so the sync should stop instead of skipping a file.
    """

    def __init__(self, message: str, status: int | None = None, fatal: bool = False):
        super().__init__(message)
        self.status = status
        self.fatal = fatal


class PaperSource(Protocol):
    def head_commit(self) -> str: ...
    def list_papers(self, commit: str) -> list[PaperRef]: ...
    def fetch(self, ref: PaperRef) -> bytes: ...


def normalize_papers_path(papers_path: str) -> str:
    return (papers_path or "").strip().strip("/")


def is_paper_path(path: str, papers_path: str = "") -> bool:
    """True if `path` has a paper extension and lies under `papers_path`."""
    prefix = normalize_papers_path(papers_path)
    if prefix and not (path == prefix or path.startswith(prefix + "/")):
        return False
    return path.lower().endswith(PAPER_EXTENSIONS)


def git_blob_sha(data: bytes) -> str:
    """The sha git assigns to a blob with this content (SHA-1 object format)."""
    h = hashlib.sha1()
    h.update(b"blob %d\0" % len(data))
    h.update(data)
    return h.hexdigest()


class GitHubRestSource:
    """`PaperSource` backed by the GitHub REST API."""

    def __init__(
        self,
        repo: str,
        branch: str = "main",
        papers_path: str = "",
        token: str | None = None,
        *,
        api_root: str = DEFAULT_API_ROOT,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        owner, sep, name = (repo or "").strip().partition("/")
        if not owner or not sep or not name or "/" in name:
            raise ValueError(f"PAPERS_REPO must look like 'owner/name', got {repo!r}")
        if not branch:
            raise ValueError("PAPERS_BRANCH must not be empty")
        self.owner = owner
        self.name = name
        self.repo = f"{owner}/{name}"
        self.branch = branch
        self.papers_path = normalize_papers_path(papers_path)
        self._has_token = bool(token)

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "paper-assistant",
        }
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._client = httpx.Client(
            base_url=api_root,
            headers=headers,
            timeout=timeout,
            follow_redirects=True,
            transport=transport,
        )

    # -- identity ---------------------------------------------------------

    @property
    def source_id(self) -> str:
        """Identifies what is being synced; a change forces a full re-index."""
        return f"github:{self.repo}@{self.branch}:{self.papers_path}"

    def blob_url(self, commit_sha: str, path: str) -> str:
        """Browser link to a file at an exact commit (useful for citations)."""
        return f"https://github.com/{self.repo}/blob/{commit_sha}/{quote(path)}"

    # -- PaperSource ------------------------------------------------------

    def head_commit(self) -> str:
        what = f"reading the head of branch '{self.branch}'"
        resp = self._get(f"{self._repo_url()}/commits/{quote(self.branch, safe='/')}", what=what)
        sha = _json(resp, what).get("sha")
        if not isinstance(sha, str) or not sha:
            raise GitHubError(f"Unexpected response while {what}: no 'sha' field")
        return sha

    def list_papers(self, commit: str) -> list[PaperRef]:
        what = f"listing files at commit {commit[:7]}"
        resp = self._get(
            f"{self._repo_url()}/git/trees/{quote(commit, safe='')}",
            params={"recursive": "1"},
            what=what,
        )
        data = _json(resp, what)
        if data.get("truncated"):
            log.warning(
                "GitHub truncated the file tree of %s; some papers may be missing. "
                "Point PAPERS_PATH at a smaller folder if this matters.",
                self.repo,
            )
        refs: list[PaperRef] = []
        for entry in data.get("tree", []):
            if entry.get("type") != "blob" or entry.get("mode") == _SYMLINK_MODE:
                continue
            path = entry.get("path") or ""
            if not is_paper_path(path, self.papers_path):
                continue
            refs.append(
                PaperRef(
                    path=path,
                    blob_sha=entry["sha"],
                    size=int(entry.get("size") or 0),
                    commit_sha=commit,
                )
            )
        refs.sort(key=lambda r: r.path)
        return refs

    def fetch(self, ref: PaperRef) -> bytes:
        what = f"downloading {ref.path}"
        resp = self._get(
            f"{self._repo_url()}/git/blobs/{quote(ref.blob_sha, safe='')}",
            accept=RAW_MEDIA_TYPE,
            what=what,
        )
        data = resp.content
        content_type = resp.headers.get("content-type", "")
        if content_type.startswith("application/json"):
            # Raw media type not honoured: fall back to the JSON (base64) form.
            payload = _json(resp, what)
            if payload.get("encoding") != "base64" or "content" not in payload:
                raise GitHubError(f"Unexpected blob response while {what}")
            data = base64.b64decode(payload["content"])

        actual = git_blob_sha(data)
        if actual != ref.blob_sha:
            raise GitHubError(
                f"Integrity check failed while {what}: expected blob {ref.blob_sha[:7]}, "
                f"got {actual[:7]} ({len(data)} bytes)."
            )
        return data

    # -- plumbing ---------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GitHubRestSource":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _repo_url(self) -> str:
        return f"/repos/{quote(self.owner, safe='')}/{quote(self.name, safe='')}"

    def _get(
        self,
        url: str,
        *,
        what: str,
        accept: str | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        headers = {"Accept": accept} if accept else None
        try:
            resp = self._client.get(url, headers=headers, params=params)
        except httpx.HTTPError as exc:
            raise GitHubError(f"Network error while {what}: {exc}") from exc
        if resp.status_code >= 400:
            raise self._error(resp, what)
        return resp

    def _error(self, resp: httpx.Response, what: str) -> GitHubError:
        status = resp.status_code
        try:
            detail = str(resp.json().get("message", ""))
        except Exception:
            detail = resp.text[:200]

        if status == 401:
            return GitHubError(
                "GitHub rejected the token (401). Check that GITHUB_TOKEN is valid and not expired.",
                status,
                fatal=True,
            )
        if status == 429 or (status == 403 and resp.headers.get("x-ratelimit-remaining") == "0"):
            hint = "" if self._has_token else " Set GITHUB_TOKEN to get a much higher limit."
            reset = resp.headers.get("x-ratelimit-reset")
            when = f" (resets at unix time {reset})" if reset else ""
            return GitHubError(f"GitHub rate limit reached{when}.{hint}", status, fatal=True)
        if status == 403:
            return GitHubError(
                f"GitHub refused access (403) while {what} in {self.repo}. A fine-grained token "
                "needs 'Contents: Read-only' on this repository. "
                f"GitHub said: {detail}",
                status,
                fatal=True,
            )
        if status == 404:
            return GitHubError(
                f"Not found (404) while {what}. Check PAPERS_REPO={self.repo} and "
                f"PAPERS_BRANCH={self.branch}. For a private repo, the token must have access to it.",
                status,
            )
        return GitHubError(f"GitHub returned {status} while {what}: {detail}", status)


def _json(resp: httpx.Response, what: str) -> dict:
    try:
        data = resp.json()
    except ValueError as exc:
        raise GitHubError(f"GitHub returned invalid JSON while {what}") from exc
    if not isinstance(data, dict):
        raise GitHubError(f"Unexpected response shape while {what}")
    return data
