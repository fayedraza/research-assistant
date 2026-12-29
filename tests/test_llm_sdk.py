"""`AnthropicLLM` against the real anthropic SDK with a stubbed HTTP transport."""
from types import SimpleNamespace

import pytest

from paper_assistant import policy
from paper_assistant.answer import parse_response
from paper_assistant.llm import LLMConfigError, LLMError, make_llm
from paper_assistant.models import Chunk, Hit

COMMIT = "a1b2c3d" + "0" * 33


def test_request_reaches_the_wire_with_key_and_version(sdk_llm, anthropic_stub):
    anthropic_stub.queue(anthropic_stub.message([anthropic_stub.text_block("hello back")]))
    msg = sdk_llm.messages_create(
        model="test-model", max_tokens=50, messages=[{"role": "user", "content": "hello"}]
    )
    (req,) = anthropic_stub.requests
    assert req.path == "/v1/messages"
    assert req.headers["x-api-key"] == "test-key"
    assert "anthropic-version" in req.headers
    assert req.body["model"] == "test-model"
    assert req.body["max_tokens"] == 50
    assert req.body["messages"] == [{"role": "user", "content": "hello"}]
    assert msg.content[0].text == "hello back"


@pytest.mark.parametrize("banned", ["temperature", "top_p", "top_k", "tool_choice"])
def test_banned_kwargs_never_sent(sdk_llm, anthropic_stub, banned):
    with pytest.raises(ValueError):
        sdk_llm.messages_create(
            model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}], **{banned: 0}
        )
    assert anthropic_stub.requests == []


@pytest.mark.parametrize(
    "status,error_type,expected",
    [
        (400, "invalid_request_error", "400"),
        (401, "authentication_error", "ANTHROPIC_API_KEY"),
        (403, "permission_error", "403"),
        (404, "not_found_error", "ANSWER_MODEL"),
        (429, "rate_limit_error", "rate limit"),
        (529, "overloaded_error", "overloaded"),
    ],
)
def test_http_errors_become_llm_errors(sdk_llm, anthropic_stub, status, error_type, expected):
    anthropic_stub.queue(anthropic_stub.error(status, error_type))
    with pytest.raises(LLMError) as info:
        sdk_llm.messages_create(model="test-model", max_tokens=10, messages=[{"role": "user", "content": "x"}])
    assert expected in str(info.value)
    assert info.value.status == status
    assert len(anthropic_stub.requests) == 1  # max_retries=0: no hidden retries


def test_connection_failure_becomes_llm_error(sdk_llm, anthropic_stub):
    anthropic_stub.queue(anthropic_stub.CONNECTION_ERROR)
    with pytest.raises(LLMError, match="Could not reach"):
        sdk_llm.messages_create(model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}])


def test_make_llm_without_key_is_config_error():
    with pytest.raises(LLMConfigError):
        make_llm(SimpleNamespace(anthropic_api_key=None))


def test_structured_output_config_is_merged_into_body(sdk_llm, anthropic_stub, tmp_path):
    settings = SimpleNamespace(
        policy_model="test-policy", answer_model="test-answer", max_tokens=500,
        max_check_chars=6000, data_dir=tmp_path, policy_log=False,
    )
    anthropic_stub.queue(anthropic_stub.classifier("source_search"))
    decision = policy.check_request("Which papers discuss attention?", "ask", sdk_llm, settings)
    assert decision.allowed and decision.category == "source_search"

    body = anthropic_stub.requests[0].body
    assert "extra_body" not in body
    fmt = body["output_config"]["format"]
    assert fmt["type"] == "json_schema"
    assert set(fmt["schema"]["required"]) == {"category", "allowed", "reason"}
    assert body["model"] == "test-policy"
    for banned in ("temperature", "top_p", "top_k", "tool_choice"):
        assert banned not in body


def test_parse_response_reads_sdk_citation_objects(sdk_llm, anthropic_stub):
    hits = [
        Hit(1, Chunk("papers/a.pdf", 4, 0, "Self-attention relates all positions."), COMMIT, 1.0),
        Hit(2, Chunk("papers/b.md", None, 0, "BM25 ranks passages."), COMMIT, 0.5),
    ]
    citation = {
        "type": "char_location", "cited_text": "BM25 ranks passages.", "document_index": 1,
        "document_title": "papers/b.md @ a1b2c3d", "start_char_index": 0, "end_char_index": 20,
    }
    anthropic_stub.queue(anthropic_stub.message([anthropic_stub.text_block("Ranking uses BM25.", [citation])]))
    msg = sdk_llm.messages_create(model="m", max_tokens=10, messages=[{"role": "user", "content": "x"}])

    ans = parse_response(msg, hits, repo="owner/papers")
    assert ans.text == "Ranking uses BM25.[1]"
    (c,) = ans.citations
    assert c.paper_path == "papers/b.md" and c.page is None and c.commit_sha == COMMIT
    assert c.url == f"https://github.com/owner/papers/blob/{COMMIT}/papers/b.md"
    assert not ans.uncited
