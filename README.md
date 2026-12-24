# TASTE Pack 1 — Control Variant: Atomic Micro-Layer Taste Engine (FastAPI + MCP + CLI)

Pack 1 of the public TASTE cohort: the **control** implementation of an AI taste/personalization
engine that injects only the most relevant owner standards into an LLM context window, then scores
candidate output with free, deterministic rules.

[![repo](https://img.shields.io/badge/repo-DGFcorporations%2Ftaste--1--public-blue)](https://github.com/DGFcorporations/taste-1-public)
[![version](https://img.shields.io/badge/version-0.1.0-informational)](pyproject.toml)
[![python](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)

## Video walkthrough

**Not recorded yet.** Replace `https://youtu.be/REPLACE_WITH_VIDEO_ID` below once footage exists.

> https://youtu.be/REPLACE_WITH_VIDEO_ID

What to film: a terminal recording of `taste ingest <file.md>` producing provisional layers, then
`taste confirm <std_id>`, then `taste packet --type=write_doc` printing the compiled directive-block
packet — to show the provisional → owner-confirm → active state machine end to end.

## What this pack is

This is a **Python engine repository**, not a prompt pack or a skills folder. It ships the mechanics:
source modules, an ASGI API, an MCP stdio server, an operator CLI, and a contract test suite.

| Field | Value | Evidence in this repo |
|---|---|---|
| Pack number | 1 of 3 (the cohort control) | `VARIANT.md` — "VARIANT: taste-1 — the control" |
| Category | Reference implementation — LLM output-personalization engine | `taste/core.py`, `taste/inject.py`, `taste/score.py` |
| Axes under test | All-ten-baseline permutation A1 · B1 · C1 · D1 · E1 · F1 · G1 · H1 · I1 · J1 | `VARIANT.md`, `taste/__init__.py` docstring |
| Interfaces | HTTP (FastAPI over a Unix domain socket), MCP stdio, `taste` CLI | `taste/api.py`, `taste/mcp_server.py`, `taste/cli.py` |
| Storage | SQLite in WAL mode, embeddings as packed f32 `BLOB`s | `taste/store.py` |
| Embeddings | all-MiniLM-L6-v2 via fastembed (local ONNX), hashing fallback | `taste/embed.py` |
| Scorer | Deterministic rules: quoted-string violations + cosine-to-centroid | `taste/score.py` |
| Package version | `0.1.0` | `pyproject.toml`, `__version__` in `taste/__init__.py` |
| Maturity | Early mechanics release — importable package with a test suite, no packaging artifacts or license file | `pyproject.toml`, `tests/` |

**The cohort:** pack 1 is the control, [taste-2-public](https://github.com/DGFcorporations/taste-2-public)
tests a semantic-heavy permutation (LanceDB + LLM judge),
[taste-3-public](https://github.com/DGFcorporations/taste-3-public) tests a temporal knowledge graph.
Each repo is an independent implementation; the shared contract is what makes them comparable.

## Component inventory

Every path below is tracked in this repository. Purposes are taken from each file's own docstring.

### Engine modules (`taste/`)

| Module | Path | Purpose (from the file itself) |
|---|---|---|
| Package root | `taste/__init__.py` | Declares the variant and its ten permutation axes in the docstring and sets `__version__ = "0.1.0"` |
| Contract API | `taste/api.py` | The contract surface over UDS/Granian/FastAPI; every endpoint maps 1:1 to the shared contract; `create_app()` is the conformance entry point |
| Operator CLI | `taste/cli.py` | Operator surface: `ingest`, `standards`, `confirm`, `packet`, `feedback`, `queue`, `amend`, `harvest`, `resolve`, `serve` |
| Restatement | `taste/comprehend.py` | Restatement protocol — a new layer is restated as concrete implications and confirmed or corrected by the owner |
| Standards engine | `taste/core.py` | The state machine that owns every taste mutation: provisional → active → superseded\|retired; agents propose, only owner confirmation activates |
| Model driver | `taste/driver.py` | Flash-tier cloud model dispatch for candidate generation; local generation models are excluded by owner directive |
| Embedding | `taste/embed.py` | C1 permutation — all-MiniLM-L6-v2 via fastembed (ONNX, local), with a deterministic hashing embedder fallback (`TASTE_EMBED=hash`) |
| Feedback | `taste/feedback.py` | One owner-feedback write path shared by HTTP and MCP; a decision record is written only when the rationale has content |
| Harvest | `taste/harvest.py` | Extracts provisional layers and conventions from task executions; learned patterns land strictly in the inferred queue |
| Hone | `taste/hone.py` | F1 permutation — best-of-3, taste-scored, with a pluggable candidate generator and a deterministic offline default |
| Ingest | `taste/ingest.py` | Cold-start pipeline: docs → candidate layers + restatements, by deterministic extraction; nothing activates here |
| Inject | `taste/inject.py` | I1 permutation — packet compiler emitting directive blocks (never/do/why + exemplars); deterministic, same corpus + input → same packet |
| Interview | `taste/interview.py` | E1 permutation — adaptive 3-question interview targeting only what the corpus cannot resolve |
| MCP server | `taste/mcp_server.py` | The fleet interface: four contract tools calling the same functions as their HTTP routes; run with `python -m taste.mcp_server` |
| Mirror | `taste/mirror.py` | Intent echo before execution — attended runs require owner confirmation, unattended marks `inferred=true` and queues for review |
| Wire models | `taste/models.py` | Self-contained contract-v1 wire shapes; the conformance suite is the arbiter of contract-equivalence |
| Score | `taste/score.py` | D1 permutation — the rules scorer: negative lexical violation check plus positive cosine against the relevant-layer centroid |
| Segments | `taste/segments.py` | J1 permutation — fixed declarative segmentation by task type; each segment gets its own packet and hone budget |
| Store | `taste/store.py` | G1 permutation — SQLite WAL storage with packed f32 embedding BLOBs; plain cosine over loaded vectors by design |
| Triage | `taste/triage.py` | Amendment proposals and review-queue resolution; only the owner activates by confirming with rationale |

### Test suite (`tests/`)

| File | Path | Covers |
|---|---|---|
| Fixture setup | `tests/conftest.py` | Shared fixtures for the suite |
| Conformance | `tests/test_conformance.py` | Delegates to the bench suite via `TASTE_APP` / `TASTE_APP_FACTORY`, so `pytest tests/` stays green standalone |
| Driver | `tests/test_driver.py` | Local vault key resolution, dispatch, and offline fallback |
| Engine smoke | `tests/test_engine.py` | The whole loop end to end, in-process, offline on the hashing embedder |
| Harvest / triage | `tests/test_harvest_triage.py` | The harvest and amendment pipelines |
| Hone budget | `tests/test_hone_budget.py` | Contract bound: hone stops after 15 calls for one task |
| Import approval | `tests/test_import_approval.py` | Imported active declarations do not apply until local confirmation |
| Invariants | `tests/test_invariants.py` | Pins each load-bearing design rule plus defects found in review |
| Scoring | `tests/test_score.py` | D1 rules scoring |

### Repository files

| File | Path | Purpose |
|---|---|---|
| README | `README.md` | This document |
| Variant record | `VARIANT.md` | The thesis under test and the full A–J permutation table with the reason for each choice |
| Project metadata | `pyproject.toml` | Package `taste-1` v0.1.0, dependencies, `taste` console script, `[serve]` and `[dev]` extras, ruff and pytest config |
| Placement law | `AGENTS.md` | Root-scoped file placement law for agents working in this repo |
| Ignore rules | `.gitignore` | Keeps secrets, databases, the corpus, virtualenvs, and scratch out of Git |

## How to use it

<details>
<summary><b>Install and run the engine</b></summary>

```bash
pip install -e ".[serve]"     # engine + granian serving extra
pip install -e ".[dev]"       # plus pytest, httpx, ruff
```

```bash
taste serve                   # prints the ASGI start command (default socket: ./taste1.sock)
```

```bash
taste ingest docs/example.md  # extract provisional layers + restatements
taste standards --state=provisional
taste confirm <std_id>        # only owner confirmation activates
taste packet --type=write_doc # compile the packet for a task
taste feedback --pick=A --why="..."
taste queue
```

Environment variables read by the engine: `TASTE1_DB` (store location), `TASTE_EMBED` (set `hash` to
force the offline embedder fallback), `TASTE_OFFLINE`, `TASTE_ENV_FILE`. The conformance harness
additionally passes `TASTE_APP` / `TASTE_APP_FACTORY` when running the bench suite against
`create_app()` — see `tests/test_conformance.py`.

</details>

<details>
<summary><b>(a) Clone the whole repository</b></summary>

```bash
git clone https://github.com/DGFcorporations/taste-1-public.git
```

</details>

<details>
<summary><b>(b) Clone with the GitHub CLI</b></summary>

```bash
gh repo clone DGFcorporations/taste-1-public
```

</details>

<details>
<summary><b>(c) Download as a ZIP</b></summary>

On <https://github.com/DGFcorporations/taste-1-public>, click the green **Code** button →
**Download ZIP**. No git required.

</details>

<details>
<summary><b>(d) Sparse-checkout just the engine source</b></summary>

Grabs only the `taste/` package without the test suite:

```bash
git clone --no-checkout --filter=blob:none https://github.com/DGFcorporations/taste-1-public.git
cd taste-1-public
git sparse-checkout init --cone
git sparse-checkout set taste
git checkout main
```

Any tracked top-level directory works as the target — `taste` or `tests`.

</details>

<details>
<summary><b>(e) Download one file raw</b></summary>

```bash
curl -LO https://raw.githubusercontent.com/DGFcorporations/taste-1-public/main/VARIANT.md
```

Substitute any tracked path for `VARIANT.md` — for example
`https://raw.githubusercontent.com/DGFcorporations/taste-1-public/main/taste/core.py`.

</details>

<details>
<summary><b>Wire the MCP server into an agent</b></summary>

The MCP server exposes exactly four contract tools — `taste_packet`, `taste_score`,
`taste_feedback`, `taste_recall` — and importing the module does not open the database; running it does.

```bash
python -m taste.mcp_server    # stdio transport; set TASTE1_DB to select the store
```

Register it as a stdio MCP server in your agent's own MCP server configuration file (consult that
product's docs for the location and schema). This repository does not prescribe or ship an agent
config path — it only provides the server command above.

</details>

## Frequently asked questions

<details>
<summary><b>Is this a skills / prompt pack I can drop into an agent?</b></summary>

No. It is a Python package that runs as a service. The agent-facing surface is the MCP stdio server
(`python -m taste.mcp_server`) or the HTTP API; the value it returns to the agent is the compiled
*taste packet* from `taste_packet` / `POST /packet`, which is the directive-block bundle meant to
travel with a work order.

</details>

<details>
<summary><b>Why is there no corpus, no database, and no example standards?</b></summary>

Deliberate. `.gitignore` excludes `data/`, `*.db`, `*.db-wal`, and `*.db-shm`, and this repository
ships mechanics only. The learned knowledge — standards, decision records, owner rationale,
persona-derived layers — stays private, because publishing it would publish the person.

</details>

<details>
<summary><b>Can I run the tests without API keys or model downloads?</b></summary>

Yes. `tests/conftest.py` pins the deterministic hashing embedder so the suite is offline and
reproducible, and both `taste/hone.py` and `taste/driver.py` fall back to deterministic offline
behaviour instead of spending tokens. Set `TASTE_EMBED=hash` to force the fallback explicitly.

```bash
pip install -e ".[dev]"
python -m pytest tests/
```

</details>

## What this repo is not

The public mechanics of TASTE variant 1 — engine code and docs only.

**What's never here:** the owner's corpus (standards, decision records, rationale, persona-derived
layers). Those live in the private repository and are the system's learned knowledge — publishing
them would publish the person.

Each trial cycle: corpus pruned → keepers stay private → mechanics worth sharing land here via the
publish decision.

---

**Part of the public TASTE cohort** — [taste-1-public](https://github.com/DGFcorporations/taste-1-public)
(control) · [taste-2-public](https://github.com/DGFcorporations/taste-2-public) (semantic-heavy) ·
[taste-3-public](https://github.com/DGFcorporations/taste-3-public) (temporal graph)

More from the owner: <https://github.com/DGFcorporations>

*This repository currently contains no `LICENSE` file, so no reuse rights are granted by it.*
