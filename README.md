# paper-assistant

A command-line research assistant that answers questions **grounded in a fixed set of research papers**.

1. A researcher uploads papers to a GitHub repository.
2. `paper-assistant` downloads and indexes them locally.
3. It answers questions using only passages from those papers. Every answer has numbered citations to the paper, page and commit.

It is built to support learning, not to replace it. It helps you:
- explore topics;
- find sources;
- check your understanding of a text;
- get grammar and tone feedback on your own writing.

It **does not write any part of your paper**. See the [acceptable-use policy](#acceptable-use-policy) below.

---

## Contents

- [How it works](#how-it-works)
- [Requirements](#requirements)
- [Setup](#setup)
- [Uploading papers](#uploading-papers)
- [Syncing the index](#syncing-the-index)
- [Asking questions](#asking-questions)
- [Grammar and tone feedback](#grammar-and-tone-feedback)
- [Other commands](#other-commands)
- [Configuration reference](#configuration-reference)
- [Exit codes](#exit-codes)
- [Acceptable-use policy](#acceptable-use-policy)
- [Troubleshooting](#troubleshooting)
- [Development](#development)

---

## How it works

```
GitHub papers repo ──sync──▶ local SQLite index (full-text, BM25) ──▶ ask
                                                                     │
               usage-policy check ◀──────────────────────────────────┘
                       │ allowed
                       ▼
     top passages ──▶ Claude (citations enabled) ──▶ answer + numbered sources
```

**Sync**
- It reads the papers repo through the GitHub API.
- It extracts text from `.pdf`, `.md` and `.txt` files and splits it into passages. A passage never crosses a page boundary.
- It stores the passages in a local SQLite full-text index.
- Only new or changed files are downloaded on later syncs.

**Ask**
1. Each question is first checked against the usage policy. A refused question never reaches the papers.
2. Allowed questions are matched against the index by keyword.
3. The best passages go to Claude, with instructions to answer only from them and cite them.
4. If no passage matches, Claude is not called. You are told the papers don't cover the question.

**Answers**
- Answers end with a **Sources** list: path, page, a short quote, and a GitHub link pinned to the exact commit.
- Background knowledge that doesn't come from the papers must be labelled `Not from the papers:`.
- An answer with substantial uncited content carries the warning *"uncited content — verify it against the papers"*.

---

## Requirements

- **Python 3.10 or newer**, with `sqlite3` built with FTS5. Official python.org builds and most Linux distribution builds include it. The tool tells you if yours doesn't.
- **A GitHub repository for the papers.** It can be public or private.
- **An Anthropic API key.** It is needed for `ask` and `check`, but not for `sync`, `papers` or `status`.
- **A GitHub token**, only if the papers repo is private or you hit the anonymous rate limit.

---

## Setup

### 1. Install

```bash
git clone <this-repo-url> paper-assistant
cd paper-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

This installs the `paper-assistant` command. `python -m paper_assistant ...` also works.

### 2. Configure

Copy the example settings file and edit it:

```bash
cp .env.example .env
```

Minimum settings:

```dotenv
PAPERS_REPO=your-github-user/your-papers-repo
ANTHROPIC_API_KEY=sk-ant-...
# Only for a private repo (or to raise GitHub's rate limit):
GITHUB_TOKEN=github_pat_...
```

How settings are read:
- `PAPERS_REPO` accepts `owner/name`. A pasted `https://github.com/owner/name` or `owner/name.git` also works.
- Settings come from the environment and from a `.env` file **in the directory where you run the command**. Real environment variables take precedence over `.env`.
- Use `--env-file PATH` to point at a different file.

**Never commit `.env`.** It holds your keys, and `.gitignore` already excludes it.

### 3. Create a GitHub token (private repos only)

Create a **fine-grained personal access token**:
1. Limit it to the papers repository only.
2. Give it the single permission **Contents: Read-only**.

The tool never writes to GitHub.

### 4. Check the configuration

```bash
paper-assistant status
```

This shows every setting, with secrets shown only as `set` or `not set`, and the state of the local index.

---

## Uploading papers

Papers live in their **own GitHub repository**, separate from this code. This is the setup the tool expects, and the code repo's `.gitignore` ignores `*.pdf`.

**Supported files**

| Type | Citations point to |
|---|---|
| `.pdf` | the page number |
| `.md`, `.txt` | the file (no pages) |

Other file types are ignored.

**Uploading through the GitHub website**
1. Open the papers repo.
2. Choose **Add file → Upload files**.
3. Drag in the PDFs. Optionally choose a folder, for example `papers/`.
4. Commit.

**Uploading with git**

```bash
git clone https://github.com/your-github-user/your-papers-repo
cd your-papers-repo
mkdir -p papers && cp ~/Downloads/*.pdf papers/
git add papers && git commit -m "Add papers" && git push
```

**Tips**
- **Use descriptive file names**, such as `papers/vaswani-2017-attention.pdf`. The file path is how papers are identified in answers and in `--paper` filters.
- **Keep papers in one folder** if the repo holds other files. Set `PAPERS_PATH=papers` so only that folder is indexed. This also helps if GitHub truncates the file listing of a very large repo.
- **Scanned PDFs (images of pages) are not supported.** There is no OCR. They are listed with status `no_text`, and nothing in them can be searched. Use PDFs with selectable text.
- **Password-protected PDFs** can't be read and are listed with status `error`.
- **Large files:** GitHub limits the size of files uploaded through the website and of files pushed with git. Most papers are far below both limits.
- **Respect copyright** and your institution's licensing terms. Make the repo private if the papers may not be redistributed.

To **update** a paper, commit a new version under the same path. To **remove** one, delete it from the repo. Either way, run `sync` afterwards.

---

## Syncing the index

```bash
paper-assistant sync          # alias: paper-assistant sync-papers
```

Each sync works through these steps:
1. It reads the latest commit of `PAPERS_BRANCH`.
2. It downloads new and changed papers and checks each download against GitHub's file hash.
3. It indexes their text and drops papers that were removed from the repo.

Progress goes to stderr and a summary to stdout. Example:

```
Synced commit 3f9a2c1: 4 added, 0 updated, 0 removed, 0 unchanged.
  warning: no extractable text (scanned PDF?): papers/old-scan.pdf
```

Options and behaviour:
- `--force` re-indexes every paper.
- `-q` hides per-file progress.
- If a download fails, the command exits with code 1, and those files are retried on the next sync.
- Changing the repo, branch, folder or chunk settings triggers a full re-index automatically.

The index is stored in `DATA_DIR`, which defaults to `.paper_index/`. It is local, derived data: you can delete it at any time and run `sync` again.

---

## Asking questions

```bash
paper-assistant ask "Which papers discuss sparse attention?"
paper-assistant ask What evaluation datasets does the Smith paper use?   # quotes optional
```

Example output:

```
Two papers address sparse attention. papers/child-2019.pdf proposes factorized
attention patterns that reduce cost for long sequences.[1] papers/beltagy-2020.pdf
combines local windowed attention with a few global tokens.[2]

Sources:
[1] papers/child-2019.pdf, p.2 — "we introduce sparse factorizations of the attention matrix…" — https://github.com/…/blob/<commit>/papers/child-2019.pdf#page=2
[2] papers/beltagy-2020.pdf, p.3 — "an attention mechanism that combines a local windowed…" — https://github.com/…
```

### Options

| Option | Effect |
|---|---|
| `--paper SUBSTRING` | Only search papers whose path contains `SUBSTRING`, e.g. `--paper smith` |
| `--show-context` | Also print the retrieved passages and the policy category |
| `--json` | Print machine-readable JSON (answer, citations, `uncited` flag) |

### Interactive session

Run `ask` without a question to ask several in a row:

```bash
paper-assistant ask
> Which papers cover retrieval-augmented generation?
> Explain how the Lewis paper defines a "retriever".
> exit
```

- Type `exit`, `quit`, or press Ctrl-D to leave.
- Each question is checked and answered **on its own**. There is no memory of earlier questions, so refer to papers by name each time.

### Getting good answers

- **Use the papers' own vocabulary.** Search is keyword-based (BM25), not semantic. "Attention mechanism", a method name or a dataset name works better than a vague paraphrase. Synonyms are not matched.
- **Be specific.** A question made only of generic words ("what is it?", "summarize this paper") has nothing to search for. Name the concept, or combine a topic with `--paper`.
- **If the papers don't cover the question,** the answer says *"The indexed papers do not answer this"*, or it lists the indexed papers when nothing matched. That is the intended behaviour, not an error.
- **Always verify important claims** by following the citation links. Treat an answer marked *"uncited content — verify"* with extra care.

---

## Grammar and tone feedback

```bash
paper-assistant check my-draft.txt
cat my-draft.txt | paper-assistant check -
```

`check` reads **plain text you wrote yourself** (`.txt` or `.md`, or stdin) and returns a numbered list of issues. Each issue has:
- the original fragment;
- the issue type (grammar, spelling, punctuation, clarity or tone);
- a minimal correction.

**What it never does**
- It never returns a rewritten version of your text.
- It never adds content, arguments or citations.
- It never continues or expands your draft.

You decide which fixes to apply.

**Limits**
- The text may be at most `MAX_CHECK_CHARS` characters (default 6000). Split longer drafts.
- `.pdf` and `.docx` files are rejected. Save as plain text first.
- Grammar requests typed into `ask` are redirected to `check`.

---

## Other commands

```bash
paper-assistant papers     # list indexed papers: status, pages, passages, commit, path
paper-assistant status     # settings (secrets masked) and index state
paper-assistant --help     # all commands; `paper-assistant ask --help` for options
```

Paper statuses:
- `ok`: indexed and searchable.
- `no_text`: no extractable text, probably a scanned PDF.
- `error`: could not be read, for example an encrypted or corrupt file.

Global options:
- `-v`: debug logging and tracebacks.
- `--env-file PATH`: use another settings file.

---

## Configuration reference

All settings are environment variables or `.env` entries. See `.env.example`.

**GitHub**

| Variable | Default | Meaning |
|---|---|---|
| `PAPERS_REPO` | — (required) | Papers repo, `owner/name` |
| `PAPERS_BRANCH` | `main` | Branch to sync |
| `PAPERS_PATH` | repo root | Only index this folder |
| `GITHUB_TOKEN` | not set | Fine-grained token, Contents: Read-only. Needed for private repos |

**Anthropic**

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | not set | Required for `ask` and `check` |
| `ANSWER_MODEL` | `claude-opus-5-5` | Model used for answers and grammar feedback |
| `POLICY_MODEL` | `claude-opus-5-5` | Model used for the usage-policy check |
| `MAX_TOKENS` | `1500` | Maximum length of an answer. Raise it if answers are cut off |

**Index and retrieval**

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `.paper_index` | Where the local index (and the optional policy log) is stored |
| `TOP_K` | `8` | Passages sent to the model per question |
| `MAX_PER_PAPER` | `3` | At most this many of those passages from one paper |
| `CHUNK_CHARS` | `1200` | Maximum passage length in characters (at least 200) |
| `CHUNK_OVERLAP` | `200` | Characters repeated between consecutive passages. Keep it at most half of `CHUNK_CHARS` |
| `MAX_CHECK_CHARS` | `6000` | Maximum text length for `check` |

**Audit**

| Variable | Default | Meaning |
|---|---|---|
| `POLICY_LOG` | `off` | `on` appends one line per request to `DATA_DIR/policy_log.jsonl`. The line holds only the time, mode, category and whether the request was allowed, never the question text |

Model ids change over time, so they live in configuration. If you get a "model not found (404)" error, set `ANSWER_MODEL` and `POLICY_MODEL` to a model your key can use.

---

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | Runtime error (GitHub, Anthropic, index), or some downloads failed during `sync` |
| 2 | Configuration or usage error |
| 3 | Request refused by the usage policy |
| 130 | Interrupted (Ctrl-C) |

---

## Acceptable-use policy

This assistant is an **optional aid for learning and research**. It is not a writing service. The paper you submit must be your own work. Using generative AI to produce it is an ethical issue, and the tool is designed to refuse.

### You may use it to

1. **Explore potential topics of inquiry.** Ask what themes, debates, gaps or open questions the papers raise, or which research questions could be investigated.
2. **Make initial searches for sources.** Find which of the indexed papers, and which passages, discuss a topic, method or result.
3. **Confirm your understanding of a complex text.** Ask for an explanation of a concept or section, or ask *"Is my reading of this paper correct: …"* and compare your summary with the cited passages.
4. **Check your own writing for grammar and tone,** with `paper-assistant check`. You get a list of issues and minimal fixes, not a rewrite.

### You may not use it to

- write or draft any part of your paper: abstract, introduction, literature review, methods, discussion, conclusion, or individual paragraphs;
- produce an outline or thesis statement **for your own paper**;
- expand notes or bullet points into prose, or continue or finish a draft;
- paraphrase, reword or "make more academic" text wholesale, including to avoid plagiarism or AI-detection tools;
- write summaries or annotated bibliographies intended for submission;
- generate references for your paper.

The purpose of the request matters, not the wording:
- *"Summarize this paper so I understand it"* is allowed.
- *"Summarize this paper for my literature review section"* is not.

### How it is enforced

**Before anything else happens**
- Every `ask` question and every `check` text is classified against this policy.
- A request is refused when it is paper generation, unrelated to the papers, or sent to the wrong command.
- A refusal comes with suggestions for rephrasing it as an allowed request.
- Refused questions are never answered and never searched against the papers.

**If the policy check itself fails**
- If the policy check can't run, for example because of a network error, the request is refused. Retry later.

**What answers and feedback look like**
- Answers explain the papers in the assistant's own voice, with citations. They are not written as text to paste into a paper.
- If a question mixes an allowed request with a writing request, only the understanding part is answered.
- `check` is limited to listing issues and minimal fixes.

**Optional audit log**
- An optional log (`POLICY_LOG=on`) records only the category of each request and whether it was allowed. It never records the question text.

### Your responsibilities

- **Follow your institution's and instructor's AI-use policy.** Where it is stricter than this one, it wins. Disclose your use of AI tools whenever you are required to.
- **Verify before you rely on anything.** Answers can be incomplete or wrong. Check the cited passages yourself, and cite the **original papers**, never this assistant.
- **Don't try to get around the guardrail.** The classifier is not perfect. If it answers something it shouldn't have, that does not make the use acceptable.

**Instructors and researchers:** the boundaries described here are set in the classifier prompt in `src/paper_assistant/policy.py`. Adjust them there if your course's policy differs, for example if outlines are permitted.

---

## Troubleshooting

| Symptom | What to do |
|---|---|
| `PAPERS_REPO is not set` | Add it to `.env` in the directory you run the command from, or export it |
| `ANTHROPIC_API_KEY is not set` | Needed for `ask`/`check` only. Add it to `.env` |
| `GitHub refused access (403)` / `Not found (404)` | Check `PAPERS_REPO` and `PAPERS_BRANCH`. For a private repo, the token needs **Contents: Read-only** on that repo |
| `GitHub rate limit reached` | Set `GITHUB_TOKEN`; authenticated requests have a much higher limit |
| `no index found … Run paper-assistant sync first` | Run `paper-assistant sync` |
| `the index has no searchable passages` | Papers may be scanned PDFs. Check `paper-assistant papers` for `no_text` |
| "No passages in the indexed papers support an answer" | Use terms that actually appear in the papers, or check `--paper` |
| `Model … was not found (404)` | Set `ANSWER_MODEL` and `POLICY_MODEL` to an available model id |
| `Anthropic rejected the request (400)` | Upgrade the `anthropic` package; citations and structured outputs need a recent SDK |
| "The usage-policy check is unavailable" | Temporary API problem. Retry |
| Answer ends with "cut off at MAX_TOKENS" | Increase `MAX_TOKENS` |
| `sqlite3 was built without FTS5` | Use an official python.org or distribution Python build |
| `Index … has schema X, expected Y` | Delete the `DATA_DIR` folder and run `sync` again |

Add `-v` to any command for debug output.

---

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests run offline. GitHub and Claude are replaced with fakes.

Project layout:

```
src/paper_assistant/
  config.py         settings from env/.env
  github_source.py  GitHub REST client (read-only)
  extract.py        PDF/Markdown/text extraction
  chunking.py       page-bounded passages
  index_store.py    SQLite + FTS5 index
  sync.py           source → extract → chunk → index
  retrieval.py      question → FTS5 query, BM25, per-paper cap
  policy.py         usage-policy guardrail and `check` prompt
  answer.py         grounded answering with citations
  llm.py            Anthropic client wrapper
  cli.py            command-line interface
tests/              offline tests
```
