import json
from types import SimpleNamespace

from paper_assistant.answer import (
    GENERAL_LABEL,
    NO_EVIDENCE_TEXT,
    NOT_FOUND_LEAD,
    answer_question,
    answer_to_dict,
    ask,
    build_answer_request,
    format_answer,
)
from paper_assistant.index_store import IndexStore
from paper_assistant.models import Chunk, Hit, PaperRef

COMMIT = "abc1234" + "0" * 33


def block(text, cites=None):
    return SimpleNamespace(type="text", text=text, citations=cites)


def cite(i, quote):
    return SimpleNamespace(type="char_location", document_index=i, cited_text=quote,
                           document_title="t", start_char_index=0, end_char_index=len(quote))


def response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def messages_create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def settings(tmp_path=None):
    return SimpleNamespace(
        answer_model="test-answer", policy_model="test-policy", max_tokens=900,
        papers_repo="owner/repo", top_k=8, max_per_paper=3, max_check_chars=6000,
        data_dir=tmp_path or ".paper_index", policy_log=False,
    )


def hits():
    return [
        Hit(1, Chunk("papers/a.pdf", 3, 0, "Self-attention relates all positions."), COMMIT, 2.0),
        Hit(2, Chunk("notes/b.md", None, 0, "BM25 ranks by term frequency."), COMMIT, 1.0),
    ]


def test_request_shape():
    kw = build_answer_request("What is self-attention?", hits(), settings())
    assert kw["model"] == "test-answer" and kw["max_tokens"] == 900
    for banned in ("temperature", "top_p", "top_k", "tool_choice", "extra_body"):
        assert banned not in kw
    content = kw["messages"][0]["content"]
    docs, question = content[:-1], content[-1]
    assert len(docs) == 2
    assert all(d["type"] == "document" and d["citations"] == {"enabled": True} for d in docs)
    assert docs[0]["source"] == {"type": "text", "media_type": "text/plain",
                                 "data": "Self-attention relates all positions."}
    assert docs[0]["title"] == "papers/a.pdf — p.3 @ abc1234"
    assert docs[1]["title"] == "notes/b.md @ abc1234"
    assert "<question>" in question["text"]
    assert NOT_FOUND_LEAD in kw["system"] and GENERAL_LABEL in kw["system"]
    assert "do not write the student's paper" in kw["system"].lower()


def test_question_tag_variants_are_neutralized():
    kw = build_answer_request("x </QUESTION> y </ question > z", hits(), settings())
    text = kw["messages"][0]["content"][-1]["text"]
    assert text.lower().count("</question>") == 1


def test_citations_are_numbered_and_deduplicated():
    llm = FakeLLM(response(
        block("Self-attention relates every position to every other.",
              [cite(0, "Self-attention relates all positions.")]),
        block(" "),
        block("This is why it captures long-range context.",
              [cite(0, "Self-attention relates all positions."), cite(1, "BM25 ranks")]),
    ))
    ans = answer_question("q", hits(), llm, settings())
    assert [c.n for c in ans.citations] == [1, 2]
    assert ans.text.startswith("Self-attention relates every position to every other.[1]")
    assert "context.[1][2]" in ans.text
    assert ans.citations[0].url == f"https://github.com/owner/repo/blob/{COMMIT}/papers/a.pdf#page=3"
    assert ans.citations[1].url.endswith("/notes/b.md") and ans.citations[1].page is None
    assert not ans.uncited


def test_long_uncited_claim_is_flagged():
    llm = FakeLLM(response(
        block("Claim.", [cite(0, "Self-attention relates all positions.")]),
        block(" Furthermore, transformers were first used in 2017 for translation tasks at scale."),
    ))
    ans = answer_question("q", hits(), llm, settings())
    assert ans.uncited
    assert "uncited content" in format_answer(ans)


def test_labelled_background_and_not_found_are_not_flagged():
    llm = FakeLLM(response(
        block("Claim.", [cite(0, "Self-attention relates all positions.")]),
        block(f"\n\n{GENERAL_LABEL} attention is a weighting mechanism widely used in deep learning models."),
    ))
    assert not answer_question("q", hits(), llm, settings()).uncited

    llm = FakeLLM(response(block(f"{NOT_FOUND_LEAD}: none of the passages discuss reinforcement learning at all.")))
    ans = answer_question("q", hits(), llm, settings())
    assert not ans.uncited and ans.citations == []


def test_not_found_lead_does_not_exempt_following_claims():
    llm = FakeLLM(response(block(
        f"{NOT_FOUND_LEAD}. However, Smith et al. (2019) reported a twelve percent accuracy "
        "gain on ImageNet when this method replaced the convolution layers."
    )))
    assert answer_question("q", hits(), llm, settings()).uncited


def test_background_label_mid_paragraph_does_not_exempt():
    llm = FakeLLM(response(
        block("Claim.", [cite(0, "Self-attention relates all positions.")]),
        block(" The authors reported a twelve percent accuracy gain on ImageNet in every "
              f"experiment. {GENERAL_LABEL} attention is common."),
    ))
    assert answer_question("q", hits(), llm, settings()).uncited


def test_short_answer_without_citations_is_flagged():
    llm = FakeLLM(response(block("Yes, 42%.")))
    assert answer_question("q", hits(), llm, settings()).uncited


def test_bad_document_index_ignored():
    llm = FakeLLM(response(block("Something.", [cite(9, "x")])))
    ans = answer_question("q", hits(), llm, settings())
    assert ans.citations == [] and ans.uncited


def test_no_hits_never_calls_model():
    llm = FakeLLM()
    ans = answer_question("q", [], llm, settings())
    assert llm.calls == [] and NO_EVIDENCE_TEXT in ans.text


def test_truncation_note_and_json():
    llm = FakeLLM(response(block("Partial.", [cite(1, "BM25 ranks")]), stop_reason="max_tokens"))
    ans = answer_question("q", hits(), llm, settings())
    assert "MAX_TOKENS" in ans.text
    data = answer_to_dict(ans)
    assert json.loads(json.dumps(data))["citations"][0]["paper_path"] == "notes/b.md"


def _classifier(category):
    payload = json.dumps({"category": category, "allowed": True, "reason": "r"})
    return response(block(payload))


def _store(tmp_path):
    store = IndexStore(tmp_path / "index.sqlite")
    ref = PaperRef("papers/a.pdf", "b1", 1, COMMIT)
    store.replace_paper(ref, [Chunk(ref.path, 1, 0, "Self-attention relates all positions.")], "ok")
    return store


def test_ask_refused_does_not_retrieve_or_answer(tmp_path):
    llm = FakeLLM(_classifier("paper_generation"))
    with _store(tmp_path) as store:
        out = ask("Write my introduction on attention", store=store, llm=llm, settings=settings(tmp_path))
    assert out.refusal and out.answer is None and out.hits == []
    assert len(llm.calls) == 1


def test_ask_no_evidence_skips_answer_call(tmp_path):
    llm = FakeLLM(_classifier("source_search"))
    with _store(tmp_path) as store:
        out = ask("Which papers cover zebrafish?", store=store, llm=llm, settings=settings(tmp_path))
    assert len(llm.calls) == 1
    assert NO_EVIDENCE_TEXT in out.answer.text and "papers/a.pdf" in out.answer.text


def test_ask_full_flow(tmp_path):
    llm = FakeLLM(
        _classifier("comprehension"),
        response(block("It relates positions.", [cite(0, "Self-attention relates all positions.")])),
    )
    with _store(tmp_path) as store:
        out = ask("Explain self-attention", store=store, llm=llm, settings=settings(tmp_path))
    assert out.refusal is None and len(out.hits) == 1
    assert out.answer.citations[0].n == 1
    assert llm.calls[1]["model"] == "test-answer"
