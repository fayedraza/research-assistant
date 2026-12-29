import io
import json
from types import SimpleNamespace

from paper_assistant.cli import EXIT_CONFIG, EXIT_ERROR, EXIT_OK, EXIT_REFUSED, Deps, main
from paper_assistant.models import PaperRef

QUOTE = "Self-attention relates all positions in a sequence to each other."
TEXT = ((QUOTE + " ") * 10).encode()


class FakeSource:
    source_id = "fake"

    def __init__(self, files):
        self.files = dict(files)
        self.closed = False

    def head_commit(self):
        return "f" * 40

    def list_papers(self, commit):
        return [
            PaperRef(path=p, blob_sha=f"sha-{len(d)}", size=len(d), commit_sha=commit)
            for p, d in sorted(self.files.items())
        ]

    def fetch(self, ref):
        return self.files[ref.path]

    def close(self):
        self.closed = True


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def messages_create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def block(text, cites=None):
    return SimpleNamespace(type="text", text=text, citations=cites)


def cite(i, quote):
    return SimpleNamespace(type="char_location", document_index=i, cited_text=quote,
                           document_title="t", start_char_index=0, end_char_index=len(quote))


def response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


def classifier(category):
    return response(block(json.dumps({"category": category, "allowed": True, "reason": "r"})))


def cited_answer():
    return response(block("It relates every position to every other.", [cite(0, QUOTE)]))


class Harness:
    def __init__(self, tmp_path):
        self.tmp_path = tmp_path
        self.env_file = tmp_path / "test.env"
        self.env_file.write_text("")
        self.env = {
            "PAPERS_REPO": "owner/repo",
            "DATA_DIR": str(tmp_path / "idx"),
            "ANTHROPIC_API_KEY": "test-key",
            "ANSWER_MODEL": "test-answer",
            "POLICY_MODEL": "test-policy",
        }
        self.source = FakeSource({"papers/attention.txt": TEXT})
        self.llm = FakeLLM()
        self.llm_built = 0

    def run(self, *argv, stdin=""):
        out, err = io.StringIO(), io.StringIO()

        def make_llm(settings):
            self.llm_built += 1
            return self.llm

        deps = Deps(
            make_llm=make_llm,
            make_source=lambda settings: self.source,
            environ=self.env,
            stdin=io.StringIO(stdin),
            stdout=out,
            stderr=err,
        )
        code = main(["--env-file", str(self.env_file), *argv], deps)
        return code, out.getvalue(), err.getvalue()


def test_sync_then_ask(tmp_path):
    h = Harness(tmp_path)
    code, out, _ = h.run("sync")
    assert code == EXIT_OK and "1 added" in out
    assert h.source.closed

    h.llm = FakeLLM(classifier("comprehension"), cited_answer())
    code, out, _ = h.run("ask", "Explain", "self-attention")
    assert code == EXIT_OK
    assert "[1]" in out and "Sources:" in out and "papers/attention.txt" in out
    assert h.llm.calls[1]["model"] == "test-answer"


def test_sync_papers_alias_and_up_to_date(tmp_path):
    h = Harness(tmp_path)
    assert h.run("sync-papers")[0] == EXIT_OK
    code, out, _ = h.run("sync-papers", "-q")
    assert code == EXIT_OK and "up to date" in out


def test_ask_before_sync_points_to_sync(tmp_path):
    h = Harness(tmp_path)
    code, _, err = h.run("ask", "What is self-attention?")
    assert code == EXIT_ERROR and "sync" in err
    assert h.llm_built == 0


def test_ask_refused_never_answers(tmp_path):
    h = Harness(tmp_path)
    h.run("sync")
    h.llm = FakeLLM(classifier("paper_generation"))
    code, out, _ = h.run("ask", "Write my introduction about attention")
    assert code == EXIT_REFUSED and "can't write" in out
    assert len(h.llm.calls) == 1


def test_ask_json(tmp_path):
    h = Harness(tmp_path)
    h.run("sync")
    h.llm = FakeLLM(classifier("comprehension"), cited_answer())
    code, out, _ = h.run("ask", "--json", "--show-context", "Explain self-attention")
    data = json.loads(out)
    assert code == EXIT_OK and data["refused"] is False
    assert data["citations"][0]["paper_path"] == "papers/attention.txt"
    assert data["context"][0]["page"] is None


def test_interactive_session(tmp_path):
    h = Harness(tmp_path)
    h.run("sync")
    h.llm = FakeLLM(classifier("comprehension"), cited_answer(), classifier("paper_generation"))
    stdin = "Explain self-attention\n\nWrite my abstract\nexit\nnever asked\n"
    code, out, _ = h.run("ask", stdin=stdin)
    assert code == EXIT_OK
    assert "[1]" in out and "can't write" in out
    assert len(h.llm.calls) == 3


def test_ask_without_question_and_no_input(tmp_path):
    h = Harness(tmp_path)
    h.run("sync")
    code, _, err = h.run("ask", stdin="")
    assert code == EXIT_CONFIG and "no question" in err


def test_missing_repo_is_config_error(tmp_path):
    h = Harness(tmp_path)
    del h.env["PAPERS_REPO"]
    code, _, err = h.run("status")
    assert code == EXIT_CONFIG and "PAPERS_REPO" in err


def test_anthropic_key_needed_only_for_ask(tmp_path):
    h = Harness(tmp_path)
    del h.env["ANTHROPIC_API_KEY"]
    assert h.run("sync")[0] == EXIT_OK
    code, _, err = h.run("ask", "anything")
    assert code == EXIT_CONFIG and "ANTHROPIC_API_KEY" in err


def test_check_feedback_and_refusal(tmp_path):
    h = Harness(tmp_path)
    draft = tmp_path / "draft.txt"
    draft.write_text("Their is a problem with this sentence.")
    h.llm = FakeLLM(classifier("grammar_tone"), response(block('1. "Their is" - grammar - "There is"')))
    code, out, _ = h.run("check", str(draft))
    assert code == EXIT_OK and out.startswith("1.")

    h.llm = FakeLLM(classifier("paper_generation"))
    code, out, _ = h.run("check", "-", stdin="Please write the rest of this essay.")
    assert code == EXIT_REFUSED and len(h.llm.calls) == 1


def test_check_rejects_pdf(tmp_path):
    h = Harness(tmp_path)
    code, _, err = h.run("check", str(tmp_path / "paper.pdf"))
    assert code == EXIT_ERROR and "plain-text" in err
    assert h.llm_built == 0


def test_status_and_papers(tmp_path):
    h = Harness(tmp_path)
    h.env["GITHUB_TOKEN"] = "ghp_supersecret"
    code, out, _ = h.run("status")
    assert code == EXIT_OK and "supersecret" not in out and "not created yet" in out
    assert not (tmp_path / "idx" / "index.sqlite").exists()

    h.run("sync")
    code, out, _ = h.run("papers")
    assert code == EXIT_OK and "papers/attention.txt" in out and "ok" in out
