import pytest

from paper_assistant.config import DEFAULT_MODEL, ConfigError, load_settings


def load(env, **kwargs):
    return load_settings(env_file=None, environ=env, **kwargs)


def test_minimal_defaults():
    s = load({"PAPERS_REPO": "alice/papers"})
    assert s.repo_owner == "alice"
    assert s.repo_name == "papers"
    assert s.papers_branch == "main"
    assert s.answer_model == DEFAULT_MODEL
    assert s.github_token is None
    assert s.db_path.name == "index.sqlite"


def test_repo_url_is_normalized():
    s = load({"PAPERS_REPO": "https://github.com/alice/papers.git"})
    assert s.papers_repo == "alice/papers"


def test_missing_repo_is_reported():
    with pytest.raises(ConfigError) as exc:
        load({})
    assert exc.value.exit_code == 2
    assert any("PAPERS_REPO" in p for p in exc.value.problems)


def test_anthropic_key_only_required_on_demand():
    load({"PAPERS_REPO": "alice/papers"})  # sync-style: fine without key
    with pytest.raises(ConfigError) as exc:
        load({"PAPERS_REPO": "alice/papers"}, require_anthropic=True)
    assert any("ANTHROPIC_API_KEY" in p for p in exc.value.problems)


def test_all_problems_collected():
    with pytest.raises(ConfigError) as exc:
        load({"PAPERS_REPO": "bad", "TOP_K": "x", "CHUNK_CHARS": "300", "CHUNK_OVERLAP": "300"})
    joined = " ".join(exc.value.problems)
    assert "PAPERS_REPO" in joined and "TOP_K" in joined and "CHUNK_OVERLAP" in joined


def test_secrets_not_in_repr():
    s = load({
        "PAPERS_REPO": "alice/papers",
        "GITHUB_TOKEN": "ghp_secret",
        "ANTHROPIC_API_KEY": "sk-secret",
    })
    assert "secret" not in repr(s)
    assert "secret" not in str(s.public_summary())


def test_env_overrides_dotenv_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("PAPERS_REPO=file/repo\nTOP_K=5\n")
    s = load_settings(env_file=env_file, environ={"PAPERS_REPO": "env/repo"})
    assert s.papers_repo == "env/repo"
    assert s.top_k == 5
