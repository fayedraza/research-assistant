"""Settings for paper-assistant, loaded from environment variables and a .env file.

Precedence: real environment variables > .env file > built-in defaults.
Secrets (GITHUB_TOKEN, ANTHROPIC_API_KEY) are never included in repr() output.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from dotenv import dotenv_values

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_ENV_FILE = Path(".env")

_OWNER_RE = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
_NAME_RE = r"[A-Za-z0-9._-]{1,100}"
_REPO_RE = re.compile(rf"^{_OWNER_RE}/{_NAME_RE}$")

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


class ConfigError(Exception):
    """Raised when settings are missing or invalid. The CLI exits with ``exit_code``."""

    exit_code = 2

    def __init__(self, problems: list[str]):
        self.problems = problems
        lines = "\n".join(f"  - {p}" for p in problems)
        super().__init__(
            "Configuration problem(s):\n"
            f"{lines}\n"
            "Set these as environment variables or in a .env file (see .env.example)."
        )


@dataclass(frozen=True)
class Settings:
    # GitHub source
    papers_repo: str
    papers_branch: str = "main"
    papers_path: str = ""
    github_token: str | None = field(default=None, repr=False)

    # Anthropic
    anthropic_api_key: str | None = field(default=None, repr=False)
    answer_model: str = DEFAULT_MODEL
    policy_model: str = DEFAULT_MODEL
    max_tokens: int = 1500

    # Local index and retrieval
    data_dir: Path = Path(".paper_index")
    top_k: int = 8
    max_per_paper: int = 3
    chunk_chars: int = 1200
    chunk_overlap: int = 200
    max_check_chars: int = 6000

    # Audit
    policy_log: bool = False

    @property
    def repo_owner(self) -> str:
        return self.papers_repo.split("/", 1)[0]

    @property
    def repo_name(self) -> str:
        return self.papers_repo.split("/", 1)[1]

    @property
    def db_path(self) -> Path:
        return self.data_dir / "index.sqlite"

    @property
    def policy_log_path(self) -> Path:
        return self.data_dir / "policy_log.jsonl"

    def public_summary(self) -> dict[str, str]:
        """Settings safe to print (e.g. for `paper-assistant status`); secrets are masked."""
        return {
            "PAPERS_REPO": self.papers_repo,
            "PAPERS_BRANCH": self.papers_branch,
            "PAPERS_PATH": self.papers_path or "(repo root)",
            "GITHUB_TOKEN": "set" if self.github_token else "not set (public repo only)",
            "ANTHROPIC_API_KEY": "set" if self.anthropic_api_key else "not set",
            "ANSWER_MODEL": self.answer_model,
            "POLICY_MODEL": self.policy_model,
            "MAX_TOKENS": str(self.max_tokens),
            "DATA_DIR": str(self.data_dir),
            "TOP_K": str(self.top_k),
            "MAX_PER_PAPER": str(self.max_per_paper),
            "CHUNK_CHARS": str(self.chunk_chars),
            "CHUNK_OVERLAP": str(self.chunk_overlap),
            "MAX_CHECK_CHARS": str(self.max_check_chars),
            "POLICY_LOG": "on" if self.policy_log else "off",
        }


def _normalize_repo(raw: str) -> str:
    repo = raw.strip()
    for prefix in ("https://github.com/", "http://github.com/", "github.com/"):
        if repo.lower().startswith(prefix):
            repo = repo[len(prefix):]
            break
    repo = repo.strip("/")
    if repo.endswith(".git"):
        repo = repo[: -len(".git")]
    return repo


class _Reader:
    """Reads typed values from a merged mapping and collects problems instead of failing fast."""

    def __init__(self, values: Mapping[str, str | None]):
        self._values = values
        self.problems: list[str] = []

    def str_or_none(self, name: str) -> str | None:
        value = self._values.get(name)
        if value is None:
            return None
        value = value.strip()
        return value or None

    def str_(self, name: str, default: str) -> str:
        value = self.str_or_none(name)
        return default if value is None else value

    def int_(self, name: str, default: int, minimum: int = 1) -> int:
        raw = self.str_or_none(name)
        if raw is None:
            return default
        try:
            value = int(raw)
        except ValueError:
            self.problems.append(f"{name} must be an integer, got {raw!r}")
            return default
        if value < minimum:
            self.problems.append(f"{name} must be >= {minimum}, got {value}")
            return default
        return value

    def bool_(self, name: str, default: bool) -> bool:
        raw = self.str_or_none(name)
        if raw is None:
            return default
        lowered = raw.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        self.problems.append(f"{name} must be 1/0, true/false, yes/no or on/off, got {raw!r}")
        return default


def load_settings(
    *,
    require_anthropic: bool = False,
    env_file: Path | None = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> Settings:
    """Load and validate settings.

    Args:
        require_anthropic: True for commands that call Claude (`ask`, `check`).
        env_file: path to a .env file; None skips file loading. A missing file is fine.
        environ: mapping to use instead of os.environ (for tests).

    Raises:
        ConfigError: listing every missing or invalid setting.
    """
    file_values: dict[str, str | None] = {}
    if env_file is not None and Path(env_file).is_file():
        file_values = dict(dotenv_values(env_file))
    env = os.environ if environ is None else environ
    merged: dict[str, str | None] = {**file_values, **env}

    r = _Reader(merged)

    # GitHub
    raw_repo = r.str_or_none("PAPERS_REPO")
    papers_repo = ""
    if raw_repo is None:
        r.problems.append("PAPERS_REPO is not set (expected 'owner/name')")
    else:
        papers_repo = _normalize_repo(raw_repo)
        if not _REPO_RE.match(papers_repo):
            r.problems.append(f"PAPERS_REPO must look like 'owner/name', got {raw_repo!r}")

    papers_branch = r.str_("PAPERS_BRANCH", "main")
    papers_path = r.str_("PAPERS_PATH", "").strip("/")
    github_token = r.str_or_none("GITHUB_TOKEN")

    # Anthropic
    anthropic_api_key = r.str_or_none("ANTHROPIC_API_KEY")
    if require_anthropic and anthropic_api_key is None:
        r.problems.append("ANTHROPIC_API_KEY is not set (needed for 'ask' and 'check')")
    answer_model = r.str_("ANSWER_MODEL", DEFAULT_MODEL)
    policy_model = r.str_("POLICY_MODEL", DEFAULT_MODEL)
    max_tokens = r.int_("MAX_TOKENS", 1500)

    # Index and retrieval
    data_dir = Path(r.str_("DATA_DIR", ".paper_index")).expanduser()
    top_k = r.int_("TOP_K", 8)
    max_per_paper = r.int_("MAX_PER_PAPER", 3)
    chunk_chars = r.int_("CHUNK_CHARS", 1200, minimum=200)
    chunk_overlap = r.int_("CHUNK_OVERLAP", 200, minimum=0)
    if chunk_overlap >= chunk_chars:
        r.problems.append(
            f"CHUNK_OVERLAP ({chunk_overlap}) must be smaller than CHUNK_CHARS ({chunk_chars})"
        )
    max_check_chars = r.int_("MAX_CHECK_CHARS", 6000)

    policy_log = r.bool_("POLICY_LOG", False)

    if r.problems:
        raise ConfigError(r.problems)

    return Settings(
        papers_repo=papers_repo,
        papers_branch=papers_branch,
        papers_path=papers_path,
        github_token=github_token,
        anthropic_api_key=anthropic_api_key,
        answer_model=answer_model,
        policy_model=policy_model,
        max_tokens=max_tokens,
        data_dir=data_dir,
        top_k=top_k,
        max_per_paper=max_per_paper,
        chunk_chars=chunk_chars,
        chunk_overlap=chunk_overlap,
        max_check_chars=max_check_chars,
        policy_log=policy_log,
    )
