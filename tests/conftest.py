"""Network stand-ins for end-to-end tests.

The real `GitHubRestSource` (httpx) and the real `anthropic.Anthropic` client are
used. Only their HTTP transport is replaced by `httpx.MockTransport`, so request
building, headers, response parsing and SDK error mapping all run for real,
without any network access.
"""
from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx
import pytest

from paper_assistant.cli import Deps, main
from paper_assistant.github_source import GitHubRestSource, git_blob_sha
from paper_assistant.llm import AnthropicLLM

ANTHROPIC_BASE_URL = "https://api.anthropic.com"


# ---------------------------------------------------------------------------
# PDF fixtures (no extra dependency)
# ---------------------------------------------------------------------------

def make_text_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        (
            "<< /Type /Pages /Kids ["
            + " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
            + f"] /Count {n} >>"
        ).encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for i, text in enumerate(pages):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 10 Tf 40 700 Td ({esc(text)}) Tj ET".encode("latin-1")
        objects.append(
            b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream"
        )

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


def make_blank_pdf(pages: int) -> bytes:
    """A PDF with pages but no text at all (stands in for a scanned paper)."""
    from pypdf import PdfWriter

    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# GitHub REST stand-in
# ---------------------------------------------------------------------------

class GitHubStub:
    OWNER = "owner"
    REPO = "papers"
    BRANCH = "main"

    COMMIT_1 = "a1b2c3d" + "0" * 33
    COMMIT_2 = "e4f5a6b" + "1" * 33

    PDF_PATH = "papers/transformer.pdf"
    MD_PATH = "papers/notes.md"

    PAGE1_TEXT = (
        "Convolutional filters scan local image regions and the benchmark results show "
        "strong image classification accuracy on standard datasets."
    )
    PAGE2_TEXT = (
        "Self-attention relates every token position to every other token position in the "
        "input sequence, which lets the model capture long range dependencies without recurrence."
    )
    NOTES_TEXT = (
        "# Optimisation notes\n\nGradient descent updates the model parameters step by step "
        "to minimise the training loss over many iterations of the dataset."
    )

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.ignored_files: dict[str, bytes] = {}
        self.commit = self.COMMIT_1
        self.requests: list[httpx.Request] = []
        self.corrupt: set[str] = set()
        self.base64_blobs = False
        self.fail: tuple[int, dict[str, str], dict[str, Any]] | None = None
        self.transport = httpx.MockTransport(self._handle)

    def load_default_corpus(self) -> None:
        self.files = {
            self.PDF_PATH: make_text_pdf([self.PAGE1_TEXT, self.PAGE2_TEXT]),
            self.MD_PATH: self.NOTES_TEXT.encode(),
        }
        # Present in the repo but must never be indexed.
        self.ignored_files = {
            "README.md": b"# Paper collection\n\nNot a paper.",
            "papers/figure.png": b"\x89PNG fake",
        }

    # -- helpers for assertions ------------------------------------------

    def blob_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if "/git/blobs/" in r.url.path]

    def tree_requests(self) -> list[httpx.Request]:
        return [r for r in self.requests if "/git/trees/" in r.url.path]

    # -- transport --------------------------------------------------------

    def _all_files(self) -> dict[str, bytes]:
        return {**self.ignored_files, **self.files}

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.fail is not None:
            status, headers, body = self.fail
            return httpx.Response(status, headers=headers, json=body)

        base = f"/repos/{self.OWNER}/{self.REPO}"
        path = request.url.path

        if request.method == "GET" and path == f"{base}/commits/{self.BRANCH}":
            return httpx.Response(200, json={"sha": self.commit})

        if request.method == "GET" and path == f"{base}/git/trees/{self.commit}":
            if request.url.params.get("recursive") != "1":
                return httpx.Response(400, json={"message": "stub expects recursive=1"})
            tree: list[dict[str, Any]] = [{"path": "papers", "mode": "040000", "type": "tree", "sha": "t" * 40}]
            for p, data in sorted(self._all_files().items()):
                tree.append(
                    {"path": p, "mode": "100644", "type": "blob", "sha": git_blob_sha(data), "size": len(data)}
                )
            return httpx.Response(200, json={"sha": self.commit, "tree": tree, "truncated": False})

        if request.method == "GET" and path.startswith(f"{base}/git/blobs/"):
            sha = path.rsplit("/", 1)[1]
            for p, data in self._all_files().items():
                if git_blob_sha(data) != sha:
                    continue
                if p in self.corrupt:
                    data = data + b"\ncorrupted in transit"
                if self.base64_blobs:
                    return httpx.Response(
                        200,
                        json={"sha": sha, "encoding": "base64", "content": base64.b64encode(data).decode()},
                    )
                return httpx.Response(200, content=data, headers={"content-type": "application/vnd.github.raw"})

        return httpx.Response(404, json={"message": "Not Found"})


# ---------------------------------------------------------------------------
# Anthropic Messages API stand-in
# ---------------------------------------------------------------------------

class AnthropicStub:
    CONNECTION_ERROR = object()

    def __init__(self) -> None:
        self.replies: list[Any] = []
        self.requests: list[SimpleNamespace] = []
        self.errors: list[str] = []
        self.transport = httpx.MockTransport(self._handle)

    def queue(self, *replies: Any) -> None:
        self.replies.extend(replies)

    # -- reply builders -----------------------------------------------------

    @staticmethod
    def message(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict[str, Any]:
        return {
            "id": "msg_stub",
            "type": "message",
            "role": "assistant",
            "model": "stub-model",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }

    @staticmethod
    def text_block(text: str, citations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        block: dict[str, Any] = {"type": "text", "text": text}
        if citations is not None:
            block["citations"] = citations
        return block

    @classmethod
    def classifier(cls, category: str, allowed: bool = True, reason: str = "stub") -> dict[str, Any]:
        payload = json.dumps({"category": category, "allowed": allowed, "reason": reason})
        return cls.message([cls.text_block(payload)])

    @staticmethod
    def error(status: int, error_type: str, message: str = "stubbed error") -> httpx.Response:
        return httpx.Response(
            status,
            json={"type": "error", "error": {"type": error_type, "message": message}},
            headers={"x-should-retry": "false"},
        )

    @staticmethod
    def documents(body: dict[str, Any]) -> list[dict[str, Any]]:
        content = body["messages"][0]["content"]
        if not isinstance(content, list):
            return []
        return [b for b in content if isinstance(b, dict) and b.get("type") == "document"]

    @classmethod
    def citing(cls, claim: str, title_part: str, chars: int = 80):
        """Reply builder: cite the sent document whose title contains `title_part`."""

        def build(body: dict[str, Any]) -> dict[str, Any]:
            docs = cls.documents(body)
            matches = [i for i, d in enumerate(docs) if title_part in d["title"]]
            if not matches:
                raise AssertionError(
                    f"no document title contains {title_part!r}; titles: {[d['title'] for d in docs]}"
                )
            idx = matches[0]
            quoted = docs[idx]["source"]["data"][:chars]
            citation = {
                "type": "char_location",
                "cited_text": quoted,
                "document_index": idx,
                "document_title": docs[idx]["title"],
                "start_char_index": 0,
                "end_char_index": len(quoted),
            }
            return cls.message([cls.text_block(claim, [citation])])

        return build

    # -- request views ------------------------------------------------------

    def classifier_requests(self) -> list[SimpleNamespace]:
        return [r for r in self.requests if "output_config" in r.body]

    def answer_requests(self) -> list[SimpleNamespace]:
        return [r for r in self.requests if self.documents(r.body)]

    # -- transport -----------------------------------------------------------

    def _fail(self, message: str) -> httpx.Response:
        self.errors.append(message)
        return httpx.Response(
            500,
            json={"type": "error", "error": {"type": "api_error", "message": f"stub: {message}"}},
            headers={"x-should-retry": "false"},
        )

    def _handle(self, request: httpx.Request) -> httpx.Response:
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:
            body = {}
        self.requests.append(
            SimpleNamespace(method=request.method, path=request.url.path, headers=request.headers, body=body)
        )
        if request.method != "POST" or request.url.path != "/v1/messages":
            return self._fail(f"unexpected {request.method} {request.url.path}")
        if not self.replies:
            return self._fail("no reply queued for this request")
        reply = self.replies.pop(0)
        if reply is self.CONNECTION_ERROR:
            raise httpx.ConnectError("stubbed connection failure", request=request)
        if callable(reply):
            try:
                reply = reply(body)
            except Exception as exc:  # report builder bugs instead of letting fail-closed hide them
                return self._fail(f"reply builder failed: {exc!r}")
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply, headers={"request-id": "req_stub"})


def make_sdk_client(stub: AnthropicStub, api_key: str = "test-key") -> anthropic.Anthropic:
    return anthropic.Anthropic(
        api_key=api_key,
        base_url=ANTHROPIC_BASE_URL,
        http_client=httpx.Client(transport=stub.transport),
        max_retries=0,
    )


# ---------------------------------------------------------------------------
# CLI harness
# ---------------------------------------------------------------------------

class CliHarness:
    def __init__(self, tmp_path, github: GitHubStub, anthropic_stub: AnthropicStub) -> None:
        self.tmp_path = tmp_path
        self.github = github
        self.anthropic = anthropic_stub
        self.env_file = tmp_path / "test.env"
        self.env_file.write_text("")
        self.env: dict[str, str] = {
            "PAPERS_REPO": f"{GitHubStub.OWNER}/{GitHubStub.REPO}",
            "PAPERS_BRANCH": GitHubStub.BRANCH,
            "PAPERS_PATH": "papers",
            "GITHUB_TOKEN": "ghp_stubtoken",
            "DATA_DIR": str(tmp_path / "idx"),
            "ANTHROPIC_API_KEY": "test-key",
            "ANSWER_MODEL": "test-answer",
            "POLICY_MODEL": "test-policy",
        }
        self.llm_built = 0

    def run(self, *argv: str, stdin: str = "") -> SimpleNamespace:
        out, err = io.StringIO(), io.StringIO()

        def make_llm(settings):
            self.llm_built += 1
            return AnthropicLLM(client=make_sdk_client(self.anthropic, settings.anthropic_api_key))

        def make_source(settings):
            return GitHubRestSource(
                settings.papers_repo,
                settings.papers_branch,
                settings.papers_path,
                settings.github_token,
                transport=self.github.transport,
            )

        deps = Deps(
            make_llm=make_llm,
            make_source=make_source,
            environ=self.env,
            stdin=io.StringIO(stdin),
            stdout=out,
            stderr=err,
        )
        code = main(["--env-file", str(self.env_file), *argv], deps)
        return SimpleNamespace(code=code, out=out.getvalue(), err=err.getvalue())


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def github_stub() -> GitHubStub:
    stub = GitHubStub()
    stub.load_default_corpus()
    return stub


@pytest.fixture
def anthropic_stub():
    stub = AnthropicStub()
    yield stub
    assert not stub.errors, f"Anthropic stub problems: {stub.errors}"


@pytest.fixture
def sdk_llm(anthropic_stub) -> AnthropicLLM:
    return AnthropicLLM(client=make_sdk_client(anthropic_stub))


@pytest.fixture
def cli(tmp_path, github_stub, anthropic_stub) -> CliHarness:
    return CliHarness(tmp_path, github_stub, anthropic_stub)


@pytest.fixture
def blank_pdf():
    return make_blank_pdf
