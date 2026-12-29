import httpx
import pytest

from paper_assistant.github_source import GitHubError, GitHubRestSource, git_blob_sha, is_paper_path

COMMIT = "c" * 40
PDF_BYTES = b"%PDF-1.4 fake"
MD_BYTES = b"# Notes\n\nSome text."


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path == "/repos/o/r/commits/main":
        return httpx.Response(200, json={"sha": COMMIT})
    if path == f"/repos/o/r/git/trees/{COMMIT}":
        assert request.url.params.get("recursive") == "1"
        return httpx.Response(
            200,
            json={
                "truncated": False,
                "tree": [
                    {"path": "papers", "type": "tree", "sha": "t1"},
                    {"path": "papers/a.pdf", "type": "blob", "mode": "100644",
                     "sha": git_blob_sha(PDF_BYTES), "size": len(PDF_BYTES)},
                    {"path": "papers/sub/b.md", "type": "blob", "mode": "100644",
                     "sha": git_blob_sha(MD_BYTES), "size": len(MD_BYTES)},
                    {"path": "papers/link.pdf", "type": "blob", "mode": "120000", "sha": "s", "size": 5},
                    {"path": "README.md", "type": "blob", "mode": "100644", "sha": "r", "size": 3},
                    {"path": "papers/data.csv", "type": "blob", "mode": "100644", "sha": "d", "size": 3},
                ],
            },
        )
    if path.startswith("/repos/o/r/git/blobs/"):
        assert request.headers["accept"] == "application/vnd.github.raw+json"
        sha = path.rsplit("/", 1)[1]
        body = PDF_BYTES if sha == git_blob_sha(PDF_BYTES) else MD_BYTES
        return httpx.Response(200, content=body, headers={"content-type": "application/vnd.github.raw"})
    return httpx.Response(404, json={"message": "Not Found"})


def _source(handler=_handler, **kw):
    return GitHubRestSource("o/r", "main", "papers", token="t", transport=httpx.MockTransport(handler), **kw)


def test_list_and_fetch():
    with _source() as src:
        head = src.head_commit()
        refs = src.list_papers(head)
        assert [r.path for r in refs] == ["papers/a.pdf", "papers/sub/b.md"]
        assert all(r.commit_sha == COMMIT for r in refs)
        assert src.fetch(refs[0]) == PDF_BYTES
        assert src.fetch(refs[1]) == MD_BYTES


def test_integrity_check():
    with _source() as src:
        refs = src.list_papers(src.head_commit())
        bad = type(refs[0])(path=refs[0].path, blob_sha=git_blob_sha(MD_BYTES[:-1]), size=1, commit_sha=COMMIT)
        with pytest.raises(GitHubError, match="Integrity"):
            src.fetch(bad)


def test_unauthorized_is_fatal():
    with _source(lambda req: httpx.Response(401, json={"message": "Bad credentials"})) as src:
        with pytest.raises(GitHubError) as info:
            src.head_commit()
        assert info.value.fatal


def test_bad_repo_name():
    with pytest.raises(ValueError):
        GitHubRestSource("not-a-repo")


def test_is_paper_path():
    assert is_paper_path("x/Paper.PDF", "x")
    assert not is_paper_path("xy/paper.pdf", "x")
    assert is_paper_path("any/notes.txt", "")
