from paper_assistant.index_store import IndexQueryError, IndexStore
from paper_assistant.models import Chunk, PaperRef

import pytest


def _ref(path="papers/a.pdf", blob="b1", commit="c" * 40):
    return PaperRef(path=path, blob_sha=blob, size=10, commit_sha=commit)


def test_replace_search_delete(tmp_path):
    with IndexStore(tmp_path / "idx" / "index.sqlite") as store:
        ref = _ref()
        store.replace_paper(
            ref,
            [
                Chunk(ref.path, 1, 0, "Transformers rely on self-attention."),
                Chunk(ref.path, 2, 1, "Convolutional networks use local filters."),
            ],
            "ok",
            pages=2,
        )
        assert store.known_blobs() == {"papers/a.pdf": "b1"}

        hits = store.search('"attention"', limit=5)
        assert len(hits) == 1
        assert hits[0].chunk.page == 1
        assert hits[0].commit_sha == "c" * 40

        # porter stemming: "filter" matches "filters"
        assert store.search('"filter"', limit=5)[0].chunk.page == 2
        assert store.search('"attention"', limit=5, path_filter="nomatch") == []

        # replacing drops old chunks from the FTS table too
        store.replace_paper(_ref(blob="b2"), [Chunk(ref.path, 1, 0, "Recurrent models.")], "ok")
        assert store.search('"attention"', limit=5) == []
        assert store.list_papers()[0].chunk_count == 1

        store.delete_paper(ref.path)
        assert store.known_blobs() == {}
        assert store.search('"recurrent"', limit=5) == []
        assert store.stats() == {"papers": 0, "chunks": 0}


def test_meta_and_bad_query(tmp_path):
    with IndexStore(tmp_path / "index.sqlite") as store:
        assert store.get_meta("x") is None
        store.set_meta("x", "1")
        store.set_meta("x", "2")
        assert store.get_meta("x") == "2"
        with pytest.raises(IndexQueryError):
            store.search('"unbalanced', limit=5)
