from paper_assistant.index_store import IndexStore
from paper_assistant.models import Chunk, Hit, PaperRef
from paper_assistant.retrieval import build_fts_query, cap_per_paper, query_terms, retrieve


def test_query_drops_stopwords_and_quotes_terms():
    q = build_fts_query("What does the Transformer paper say about self-attention?")
    assert q == '"transformer" OR "self" OR "attention"'


def test_query_dedupes_and_handles_empty():
    assert query_terms("attention Attention ATTENTION") == ["attention"]
    assert build_fts_query("What is it?") == ""
    assert build_fts_query("") == ""


def test_query_never_contains_raw_syntax():
    q = build_fts_query('attention" OR NEAR(x) AND (bm25')
    for term in q.split(" OR "):
        assert term.startswith('"') and term.endswith('"')


def _store(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    a = PaperRef("papers/a.pdf", "ba", 1, "c" * 40)
    b = PaperRef("papers/b.pdf", "bb", 1, "d" * 40)
    store.replace_paper(a, [Chunk(a.path, i + 1, i, f"Attention result number {i}.") for i in range(5)], "ok")
    store.replace_paper(b, [Chunk(b.path, 1, 0, "Attention in recurrent models.")], "ok")
    return store


def test_retrieve_caps_per_paper(tmp_path):
    with _store(tmp_path) as store:
        hits = retrieve(store, "attention", top_k=4, max_per_paper=2)
        paths = [h.chunk.paper_path for h in hits]
        assert paths.count("papers/a.pdf") == 2
        assert paths.count("papers/b.pdf") == 1


def test_retrieve_path_filter_and_no_match(tmp_path):
    with _store(tmp_path) as store:
        hits = retrieve(store, "attention", top_k=8, max_per_paper=0, path_filter="b.pdf")
        assert {h.chunk.paper_path for h in hits} == {"papers/b.pdf"}
        assert retrieve(store, "zebrafish", top_k=8) == []
        assert retrieve(store, "what is it", top_k=8) == []


def test_cap_per_paper_keeps_order():
    def hit(i, path):
        return Hit(i, Chunk(path, 1, i, "t"), "c", float(-i))

    hits = [hit(0, "a"), hit(1, "a"), hit(2, "b"), hit(3, "a")]
    assert [h.chunk_id for h in cap_per_paper(hits, 10, 2)] == [0, 1, 2]
