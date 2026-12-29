"""`paper-assistant sync` with the real GitHub client against a stubbed REST API."""
import pytest


def _paper_rows(out: str) -> dict[str, list[str]]:
    rows = {}
    for line in out.splitlines()[1:]:
        parts = line.split()
        if parts:
            rows[parts[-1]] = parts  # status, pages, chunks, commit, path
    return rows


def test_sync_indexes_pdf_pages_and_markdown_only(cli, github_stub):
    r = cli.run("sync")
    assert r.code == 0, r.err
    assert "2 added" in r.out

    r = cli.run("papers")
    rows = _paper_rows(r.out)
    assert set(rows) == {github_stub.PDF_PATH, github_stub.MD_PATH}  # README/png ignored
    pdf = rows[github_stub.PDF_PATH]
    assert pdf[0] == "ok" and pdf[1] == "2"
    assert pdf[3] == github_stub.COMMIT_1[:7]
    assert rows[github_stub.MD_PATH][1] == "-"


def test_github_requests_carry_token_and_api_headers(cli, github_stub):
    assert cli.run("sync").code == 0
    assert github_stub.requests
    for req in github_stub.requests:
        assert req.headers["authorization"] == "Bearer ghp_stubtoken"
        assert req.headers["x-github-api-version"] == "2022-11-28"
    for req in github_stub.blob_requests():
        assert req.headers["accept"] == "application/vnd.github.raw+json"


def test_public_repo_sends_no_authorization(cli, github_stub):
    del cli.env["GITHUB_TOKEN"]
    assert cli.run("sync").code == 0
    assert all("authorization" not in req.headers for req in github_stub.requests)


def test_incremental_sync_fetches_only_changed_blobs(cli, github_stub):
    assert cli.run("sync").code == 0
    assert len(github_stub.blob_requests()) == 2

    github_stub.requests.clear()
    github_stub.commit = github_stub.COMMIT_2
    github_stub.files[github_stub.MD_PATH] = (
        b"# Optimisation notes\n\nMomentum smooths gradient descent updates and usually "
        b"speeds up convergence of the training loss."
    )
    del github_stub.files[github_stub.PDF_PATH]

    r = cli.run("sync")
    assert r.code == 0, r.err
    assert "1 updated" in r.out and "1 removed" in r.out
    assert len(github_stub.blob_requests()) == 1

    github_stub.requests.clear()
    r = cli.run("sync")
    assert r.code == 0 and "up to date" in r.out
    assert github_stub.blob_requests() == [] and github_stub.tree_requests() == []

    rows = _paper_rows(cli.run("papers").out)
    assert set(rows) == {github_stub.MD_PATH}
    assert rows[github_stub.MD_PATH][3] == github_stub.COMMIT_2[:7]


def test_base64_blob_fallback(cli, github_stub):
    github_stub.base64_blobs = True
    r = cli.run("sync")
    assert r.code == 0, r.err
    assert "2 added" in r.out


def test_corrupted_download_is_reported_and_retried(cli, github_stub):
    github_stub.corrupt.add(github_stub.PDF_PATH)
    r = cli.run("sync")
    assert r.code == 1
    assert "will retry next sync" in r.out and github_stub.PDF_PATH in r.out
    assert "incomplete or never synced" in cli.run("status").out

    github_stub.corrupt.clear()
    r = cli.run("sync")
    assert r.code == 0, r.err
    assert "1 added" in r.out and "1 unchanged" in r.out


@pytest.mark.parametrize(
    "status,headers,with_token,expected",
    [
        (401, {}, True, ["GITHUB_TOKEN"]),
        (404, {}, True, ["PAPERS_REPO=owner/papers", "PAPERS_BRANCH=main"]),
        (403, {}, True, ["Contents: Read-only"]),
        (403, {"x-ratelimit-remaining": "0", "x-ratelimit-reset": "1700000000"}, False,
         ["rate limit", "Set GITHUB_TOKEN"]),
    ],
)
def test_github_errors_give_actionable_messages(cli, github_stub, status, headers, with_token, expected):
    if not with_token:
        del cli.env["GITHUB_TOKEN"]
    github_stub.fail = (status, headers, {"message": "stubbed failure"})
    r = cli.run("sync")
    assert r.code == 1
    for fragment in expected:
        assert fragment in r.err
    assert "ghp_stubtoken" not in r.err + r.out


def test_scanned_pdf_is_flagged_and_ask_stops_before_claude(cli, github_stub, anthropic_stub, blank_pdf):
    github_stub.files = {"papers/scan.pdf": blank_pdf(2)}
    r = cli.run("sync")
    assert r.code == 0, r.err
    assert "no extractable text" in r.out

    assert _paper_rows(cli.run("papers").out)["papers/scan.pdf"][0] == "no_text"

    r = cli.run("ask", "What does the scan say?")
    assert r.code == 1 and "no searchable passages" in r.err
    assert cli.llm_built == 0 and anthropic_stub.requests == []
