"""Command-line entry point for paper-assistant.

Commands
  sync (alias: sync-papers)  Bring the local index in line with the papers repo.
  ask [QUESTION...]          Answer a question from the indexed papers, with citations.
                             Without a question, start an interactive session.
  check FILE                 Grammar and tone feedback on text you wrote yourself.
  papers                     List the indexed papers.
  status                     Show configuration (secrets masked) and index state.

Exit codes
  0 success, 1 runtime error, 2 configuration or usage error,
  3 request refused by the usage policy, 130 interrupted.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, TextIO

from . import __version__, policy
from .answer import answer_to_dict, format_answer, format_context
from .answer import ask as run_ask
from .config import DEFAULT_ENV_FILE, ConfigError, Settings, load_settings
from .github_source import GitHubError, GitHubRestSource
from .index_store import IndexQueryError, IndexStore
from .llm import LLMError, make_llm
from .sync import sync_papers

log = logging.getLogger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CONFIG = 2
EXIT_REFUSED = 3
EXIT_INTERRUPTED = 130

NEEDS_CLAUDE = frozenset({"ask", "check"})
QUIT_WORDS = frozenset({"exit", "quit", ":q"})
NOT_TEXT_SUFFIXES = (".pdf", ".docx", ".doc", ".odt", ".rtf", ".pages")

POLICY_EPILOG = """\
Usage policy: this assistant helps you explore topics of inquiry, find sources in
the indexed papers, check your understanding of a text, and get grammar/tone
feedback on writing you did yourself (`check`). It does not write, draft,
expand or rewrite any part of your paper.
"""

INTERACTIVE_BANNER = """\
Ask questions about the indexed papers. Answers come only from the papers, with citations.
Each question is checked against the usage policy and answered on its own
(there is no memory of earlier questions). Type 'exit' or press Ctrl-D to quit."""


# ---------------------------------------------------------------------------
# Dependencies (swappable in tests)
# ---------------------------------------------------------------------------

def _default_source(settings: Settings) -> GitHubRestSource:
    return GitHubRestSource(
        settings.papers_repo,
        settings.papers_branch,
        settings.papers_path,
        settings.github_token,
    )


@dataclass
class Deps:
    make_llm: Callable[[Settings], Any] = make_llm
    make_source: Callable[[Settings], Any] = _default_source
    environ: Mapping[str, str] | None = None  # None means os.environ
    stdin: TextIO | None = None
    stdout: TextIO | None = None
    stderr: TextIO | None = None

    @property
    def inp(self) -> TextIO:
        return self.stdin or sys.stdin

    @property
    def out(self) -> TextIO:
        return self.stdout or sys.stdout

    @property
    def err(self) -> TextIO:
        return self.stderr or sys.stderr


def _error(deps: Deps, message: str) -> None:
    print(f"error: {message}", file=deps.err)


def _emit_json(deps: Deps, data: dict[str, Any]) -> None:
    print(json.dumps(data, ensure_ascii=False), file=deps.out)


def _close(obj: Any) -> None:
    close = getattr(obj, "close", None)
    if callable(close):
        close()


def _isatty(stream: Any) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper-assistant",
        description="Answer questions grounded in research papers from a GitHub repo, with citations.",
        epilog=POLICY_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="settings file to read (default: .env in the current directory)",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")

    sub = parser.add_subparsers(dest="command", metavar="COMMAND")
    sub.required = True

    s = sub.add_parser(
        "sync",
        aliases=["sync-papers"],
        help="sync papers from the GitHub repo into the local index",
        description="Download new or changed papers, extract and index their text, and drop removed ones.",
    )
    s.add_argument("--force", action="store_true", help="re-index every paper even if unchanged")
    s.add_argument("-q", "--quiet", action="store_true", help="hide per-file progress")
    s.set_defaults(handler=cmd_sync)

    a = sub.add_parser(
        "ask",
        help="ask a question about the papers (no question: interactive session)",
        description="Answer from the indexed papers only, with numbered citations to path, page and commit.",
        epilog=POLICY_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    a.add_argument("question", nargs="*", help="the question (quotes optional)")
    a.add_argument("--paper", metavar="PATH_SUBSTRING", help="only search papers whose path contains this")
    a.add_argument("--show-context", action="store_true", help="print the retrieved passages and the policy category")
    a.add_argument("--json", action="store_true", help="print JSON instead of text")
    a.set_defaults(handler=cmd_ask)

    c = sub.add_parser(
        "check",
        help="grammar and tone feedback on your own text",
        description="Lists grammar, clarity and tone issues with minimal fixes. It never rewrites your text.",
    )
    c.add_argument("file", help="plain-text file with your writing, or - for stdin")
    c.add_argument("--json", action="store_true", help="print JSON instead of text")
    c.set_defaults(handler=cmd_check)

    p = sub.add_parser("papers", help="list the indexed papers")
    p.set_defaults(handler=cmd_papers)

    st = sub.add_parser("status", help="show configuration and index state")
    st.set_defaults(handler=cmd_status)

    return parser


def _setup_logging(verbose: bool, stream: TextIO) -> None:
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    pkg = logging.getLogger("paper_assistant")
    pkg.handlers[:] = [handler]
    pkg.setLevel(logging.DEBUG if verbose else logging.WARNING)
    pkg.propagate = False
    # Sync warnings are repeated in the sync summary; only show them with -v.
    logging.getLogger("paper_assistant.sync").setLevel(logging.NOTSET if verbose else logging.ERROR)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None, deps: Deps | None = None) -> int:
    deps = deps or Deps()
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose, deps.err)

    if args.env_file != DEFAULT_ENV_FILE and not Path(args.env_file).is_file():
        _error(deps, f"settings file not found: {args.env_file}")
        return EXIT_CONFIG

    try:
        settings = load_settings(
            require_anthropic=args.command in NEEDS_CLAUDE,
            env_file=args.env_file,
            environ=deps.environ,
        )
    except ConfigError as exc:
        print(str(exc), file=deps.err)
        return exc.exit_code

    try:
        return args.handler(args, settings, deps)
    except KeyboardInterrupt:
        print("Interrupted.", file=deps.err)
        return EXIT_INTERRUPTED
    except GitHubError as exc:
        _error(deps, str(exc))
        return EXIT_ERROR
    except LLMError as exc:
        _error(deps, str(exc))
        return EXIT_ERROR
    except IndexQueryError as exc:
        _error(deps, str(exc))
        return EXIT_ERROR
    except (RuntimeError, ValueError, OSError) as exc:
        log.debug("Details:", exc_info=True)
        _error(deps, str(exc))
        return EXIT_ERROR


# ---------------------------------------------------------------------------
# sync
# ---------------------------------------------------------------------------

def cmd_sync(args: argparse.Namespace, settings: Settings, deps: Deps) -> int:
    err = deps.err
    progress = None if args.quiet else (lambda msg: print(msg, file=err))
    if not args.quiet:
        where = f"/{settings.papers_path}" if settings.papers_path else ""
        print(f"Syncing {settings.papers_repo}@{settings.papers_branch}{where} ...", file=err)

    source = deps.make_source(settings)
    try:
        with IndexStore(settings.db_path) as store:
            report = sync_papers(
                source,
                store,
                chunk_chars=settings.chunk_chars,
                chunk_overlap=settings.chunk_overlap,
                force=args.force,
                progress=progress,
            )
    finally:
        _close(source)

    print(report.summary(), file=deps.out)
    return EXIT_ERROR if report.fetch_failures else EXIT_OK


# ---------------------------------------------------------------------------
# ask
# ---------------------------------------------------------------------------

def _open_existing_index(settings: Settings, deps: Deps) -> IndexStore | None:
    if not settings.db_path.is_file():
        _error(deps, f"no index found at {settings.db_path}. Run `paper-assistant sync` first.")
        return None
    return IndexStore(settings.db_path)


def cmd_ask(args: argparse.Namespace, settings: Settings, deps: Deps) -> int:
    store = _open_existing_index(settings, deps)
    if store is None:
        return EXIT_ERROR
    with store:
        if store.stats()["chunks"] == 0:
            _error(
                deps,
                "the index has no searchable passages. Run `paper-assistant sync`; "
                "if papers are listed by `paper-assistant papers` with status no_text, "
                "they are scanned PDFs without extractable text.",
            )
            return EXIT_ERROR
        llm = deps.make_llm(settings)
        question = " ".join(args.question).strip()
        if question:
            return _answer_one(question, args, settings, store, llm, deps)
        return _interactive(args, settings, store, llm, deps)


def _context_records(hits: list[Any]) -> list[dict[str, Any]]:
    return [
        {
            "paper_path": h.chunk.paper_path,
            "page": h.chunk.page,
            "commit_sha": h.commit_sha,
            "score": h.score,
            "text": h.chunk.text,
        }
        for h in hits
    ]


def _answer_one(
    question: str,
    args: argparse.Namespace,
    settings: Settings,
    store: IndexStore,
    llm: Any,
    deps: Deps,
) -> int:
    outcome = run_ask(question, store=store, llm=llm, settings=settings, path_filter=args.paper)
    decision = outcome.decision

    if outcome.refusal is not None:
        if args.json:
            _emit_json(deps, {
                "refused": True,
                "category": decision.category,
                "reason": decision.reason,
                "message": outcome.refusal,
            })
        else:
            print(outcome.refusal, file=deps.out)
            if args.show_context:
                print(f"[policy] {decision.category}: {decision.reason}", file=deps.err)
        return EXIT_REFUSED

    answer = outcome.answer
    if answer is None:  # defensive; ask() always sets one when allowed
        _error(deps, "no answer was produced")
        return EXIT_ERROR

    if args.json:
        data = answer_to_dict(answer)
        data["refused"] = False
        data["category"] = decision.category
        if args.show_context:
            data["context"] = _context_records(outcome.hits)
        _emit_json(deps, data)
    else:
        if args.show_context:
            print(f"[policy] {decision.category}: {decision.reason}", file=deps.err)
            print(format_context(outcome.hits), file=deps.out)
            print("\n" + "=" * 60 + "\n", file=deps.out)
        print(format_answer(answer), file=deps.out)
    return EXIT_OK


def _line_reader(deps: Deps) -> tuple[Callable[[], str | None], bool]:
    """Return (read_line, interactive). read_line returns None at end of input."""
    if deps.stdin is None and _isatty(sys.stdin):
        def read_tty() -> str | None:
            try:
                return input("> ")
            except EOFError:
                print(file=deps.err)
                return None
        return read_tty, True

    stream = deps.inp
    tty = _isatty(stream)

    def read_stream() -> str | None:
        if tty:
            deps.err.write("> ")
            deps.err.flush()
        line = stream.readline()
        return line if line else None

    return read_stream, tty


def _interactive(
    args: argparse.Namespace,
    settings: Settings,
    store: IndexStore,
    llm: Any,
    deps: Deps,
) -> int:
    read_line, tty = _line_reader(deps)
    if tty:
        print(INTERACTIVE_BANNER, file=deps.err)

    asked = 0
    while True:
        try:
            line = read_line()
        except KeyboardInterrupt:
            print(file=deps.err)
            break
        if line is None:
            break
        question = line.strip()
        if not question:
            continue
        if question.lower() in QUIT_WORDS:
            break
        asked += 1
        try:
            _answer_one(question, args, settings, store, llm, deps)
        except (LLMError, IndexQueryError) as exc:
            _error(deps, str(exc))
        except KeyboardInterrupt:
            print("\n(interrupted)", file=deps.err)
        if not args.json:
            print(file=deps.out)

    if asked == 0 and not tty:
        _error(deps, 'no question given. Usage: paper-assistant ask "your question"')
        return EXIT_CONFIG
    return EXIT_OK


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------

def _read_text(name: str, deps: Deps) -> str | None:
    if name == "-":
        return deps.inp.read()
    path = Path(name)
    if path.suffix.lower() in NOT_TEXT_SUFFIXES:
        _error(deps, f"{path} is not a plain-text file. Save your text as .txt or .md, or pipe it with `check -`.")
        return None
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        _error(deps, f"could not read {path}: {exc.strerror or exc}")
        return None


def cmd_check(args: argparse.Namespace, settings: Settings, deps: Deps) -> int:
    text = _read_text(args.file, deps)
    if text is None:
        return EXIT_ERROR

    llm = deps.make_llm(settings)
    decision, feedback = policy.run_check(text, llm, settings)

    if not decision.allowed:
        message = policy.refusal_message(decision, "check")
        if args.json:
            _emit_json(deps, {
                "refused": True,
                "category": decision.category,
                "reason": decision.reason,
                "message": message,
            })
        else:
            print(message, file=deps.out)
        return EXIT_REFUSED

    if args.json:
        _emit_json(deps, {"refused": False, "category": decision.category, "feedback": feedback or ""})
    else:
        print(feedback or "No feedback was returned.", file=deps.out)
        print("\n(Feedback only. Apply the fixes you agree with yourself.)", file=deps.err)
    return EXIT_OK


# ---------------------------------------------------------------------------
# papers / status
# ---------------------------------------------------------------------------

def cmd_papers(args: argparse.Namespace, settings: Settings, deps: Deps) -> int:
    store = _open_existing_index(settings, deps)
    if store is None:
        return EXIT_ERROR
    with store:
        papers = store.list_papers()
    out = deps.out
    if not papers:
        print("The index is empty. Run `paper-assistant sync`.", file=out)
        return EXIT_OK
    print(f"{'STATUS':<8} {'PAGES':>5} {'CHUNKS':>6}  COMMIT   PATH", file=out)
    for p in papers:
        pages = "-" if p.pages is None else str(p.pages)
        print(f"{p.status:<8} {pages:>5} {p.chunk_count:>6}  {p.commit_sha[:7]:<7}  {p.path}", file=out)
    return EXIT_OK


def cmd_status(args: argparse.Namespace, settings: Settings, deps: Deps) -> int:
    out = deps.out
    summary = settings.public_summary()
    width = max(len(k) for k in summary)
    print("Configuration:", file=out)
    for key, value in summary.items():
        print(f"  {key:<{width}}  {value}", file=out)

    print("\nIndex:", file=out)
    if not settings.db_path.is_file():
        print(f"  not created yet at {settings.db_path} (run `paper-assistant sync`)", file=out)
        return EXIT_OK
    with IndexStore(settings.db_path) as store:
        stats = store.stats()
        statuses = Counter(p.status for p in store.list_papers())
        last_commit = store.get_meta("last_commit_sha")
        last_sync = store.get_meta("last_sync_at")
    print(f"  location     {settings.db_path}", file=out)
    print(f"  papers       {stats['papers']}", file=out)
    if statuses:
        print("  by status    " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items())), file=out)
    print(f"  passages     {stats['chunks']}", file=out)
    print(f"  last commit  {last_commit[:7] if last_commit else '(incomplete or never synced)'}", file=out)
    print(f"  last sync    {last_sync or '(never)'}", file=out)
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
