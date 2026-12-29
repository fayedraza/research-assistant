from paper_assistant.github_source import GitHubError
from paper_assistant.index_store import IndexStore
from paper_assistant.models import PaperRef
from paper_assistant.sync import sync_papers

TEXT_A = ("Self-attention lets every token attend to every other token. " * 10).encode()
TEXT_B = ("Gradient descent minimises the training loss step by step. " * 10).encode()


class FakeSource:
    source_id = "fake"

    def __init__(self, files: dict[str, bytes], head: str = "h1"):
        self.files = dict(files)
        self.head = head
        self.fetched: list[str] = []
        self.fail: set[str] = set()

    def head_commit(self) -> str:
        return self.head

    def list_papers(self, commit: str) -> list[PaperRef]:
        return [
            PaperRef(path=p, blob_sha=f"sha-{hash(d)}", size=len(d), commit_sha=commit)
            for p, d in sorted(self.files.items())
        ]

    def fetch(self, ref: PaperRef) -> bytes:
        if ref.path in self.fail:
            raise GitHubError("boom")
        self.fetched.append(ref.path)
        return self.files[ref.path]


def _sync(src, store, **kw):
    return sync_papers(src, store, chunk_chars=400, chunk_overlap=80, **kw)


def test_incremental_sync(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    src = FakeSource({"a.txt": TEXT_A, "b.md": TEXT_B})

    r1 = _sync(src, store)
    assert sorted(r1.added) == ["a.txt", "b.md"]
    assert store.search('"attention"', 5)

    assert _sync(src, store).up_to_date

    src.head = "h2"
    src.files["b.md"] = TEXT_A
    del src.files["a.txt"]
    src.fetched.clear()
    r3 = _sync(src, store)
    assert r3.updated == ["b.md"] and r3.removed == ["a.txt"]
    assert src.fetched == ["b.md"]
    assert not store.search('"gradient"', 5)


def test_fetch_failure_is_retried(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    src = FakeSource({"a.txt": TEXT_A})
    src.fail.add("a.txt")
    r1 = _sync(src, store)
    assert r1.fetch_failures and store.get_meta("last_commit_sha") is None

    src.fail.clear()
    r2 = _sync(src, store)
    assert not r2.up_to_date and r2.added == ["a.txt"]


def test_empty_file_marked_no_text(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    r = _sync(FakeSource({"empty.txt": b"  "}), store)
    assert r.no_text == ["empty.txt"]
    assert store.list_papers()[0].status == "no_text"


def test_changed_chunk_params_reindex(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    src = FakeSource({"a.txt": TEXT_A})
    _sync(src, store)
    src.fetched.clear()
    sync_papers(src, store, chunk_chars=600, chunk_overlap=80)
    assert src.fetched == ["a.txt"]
