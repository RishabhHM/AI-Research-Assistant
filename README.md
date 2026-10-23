# AI Research Assistant

A production-style **RAG (Retrieval-Augmented Generation)** system for AI research papers: it ingests arXiv papers, makes them searchable, and answers questions about them with cited sources, using a local LLM.

## The Problem

Hundreds of new AI papers land on arXiv every week. Keyword search misses papers that are related in meaning, general-purpose chatbots don't know recent work, and reading everything by hand doesn't scale. This project builds a searchable knowledge base of recent papers that you can ask questions and get answers **grounded in the papers themselves**.

**End goal:** daily automated ingestion from arXiv → PDF parsing → hybrid search (BM25 + vectors) → question answering with a local LLM, showing its sources → observability and a simple UI.

## Stack

| Component | Role |
|---|---|
| **FastAPI** | API server (`/health`, `/papers`, `/papers/stats`, `/ask`) |
| **PostgreSQL** + **Alembic** | Papers and their parsed content, with schema migrations; separate database for Airflow |
| **Apache Airflow 3** | Daily ingestion pipeline (DAG) |
| **Docling** | PDF parsing into sections and tables (runs in Airflow only) |
| **OpenSearch** + Dashboards | Search engine (keyword + vector) |
| **Ollama** | Local LLM (`llama3.2:1b`) |
| **Docker Compose** | Runs all services locally |
| **uv, ruff, mypy, pytest, pre-commit** | Tooling |

## Quick Start

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env                                   # fill in credentials
make build                                             # build and start all services (migrations run first)
docker compose exec ollama ollama pull llama3.2:1b    # one-time model download
uv run python -m scripts.seed_paper                    # add a sample paper
curl localhost:8000/api/v1/health                      # → "status": "ok"

uv run python -m scripts.ingest_papers --from 2026-09-01                  # fetch one day of cs.AI metadata
docker compose exec airflow airflow dags unpause arxiv_ingestion        # or run the daily pipeline
curl localhost:8000/api/v1/papers/stats                                   # papers by PDF status
```

The first `make build` takes a while: the Airflow image includes PyTorch and Docling's models (~7.5 GB).

| URL | Service |
|---|---|
| `localhost:8000/docs` | API docs |
| `localhost:8080` | Airflow (password: `make airflow-password`) |
| `localhost:5601` | OpenSearch Dashboards |

Other commands: `make dev` (local API with reload), `make test`, `make lint`, `make migrate` / `make migration m="…"`, `make check-dags`, `make reset` (wipe all data and rebuild). Run `make help` for the full list.

## Progress

| Stage | Focus | Status |
|---|---|---|
| **1** | Infrastructure: all services running, connected and health-checked | ✅ Done |
| **2** | Data pipeline: daily arXiv ingestion and PDF parsing | ✅ Done |
| **3** | Search over the ingested papers | ⏳ Next |

Commit dates for Stage 2 follow a planned weekly schedule, so the history reads as the stage was built step by step.

### Stage 1: Infrastructure

The goal was a *walking skeleton*: every service running and wired together before any AI logic. Each step left the system working and got its own commit.

1. **Tooling:** uv project, ruff, pytest, pre-commit, Makefile.
2. **Config:** a single `Settings` class (pydantic-settings) reading from `.env`.
3. **API skeleton:** FastAPI with startup/shutdown handling (`lifespan`) and `/ping`.
4. **Postgres:** database layer (engine + per-request sessions), `/health` endpoint, then the API containerised.
5. **First feature, papers:** model → schemas → repository → router, plus a seed script.
6. **Services, one at a time:** Ollama → OpenSearch → Airflow, each with a client created once at startup and an entry in `/health`.
7. **`/ask` contract:** the final request/response shape, with a mock answer for now.
8. **Hardening:** ports bound to localhost, contract tests, constraint naming conventions, `make reset`.

### Key Learnings

- **Infrastructure first.** Wiring, config and failure handling cause more trouble than models do, so they came first.
- **Separate layers:** routers (HTTP) → repositories / services → models. Shared code never imports FastAPI, so Airflow reuses the same database and client code as the API.
- **Create expensive things once.** Connection pools and HTTP clients are made at startup; database sessions are per request.
- **Decide what "down" means for each service.** No database → the API refuses to start. No LLM or search → it starts and `/health` reports "degraded".
- **Know where code runs.** `localhost` on your machine is not `localhost` inside a container; containers reach each other by service name.
- **Contracts first.** Define the API shape early (even with a mock); adding fields later is safe, removing them breaks clients.
- **Use current versions deliberately.** Airflow 3 (not 2) was chosen so DAGs can import the app's SQLAlchemy 2 code.

### Stage 2: Data Pipeline

A daily Airflow DAG fills the database with recent cs.AI papers and their parsed content, without supervision.

1. **arXiv client:** parses the Atom feed (version-less IDs, old-style IDs), one shared 3-second rate limiter for every request, retries with backoff, paging.
2. **Migrations:** Alembic, run by a one-off `migrate` container before the API and Airflow start.
3. **Metadata ingestion:** one idempotent `INSERT … ON CONFLICT` per batch; a new PDF version queues the paper for parsing again.
4. **PDFs:** downloaded through the same rate limiter into an atomic, versioned on-disk cache; parsed by Docling into sections, with tables as Markdown.
5. **Processing queue:** each paper's PDF status (`pending / parsed / failed / skipped`), attempts and last error live in Postgres; one transaction per paper.
6. **Docling only where it runs:** installed in the Airflow image only, CPU-only PyTorch, models baked into the image, runtime downloads blocked.
7. **Daily DAG:** an overlapping 5-day fetch window, retries, timeouts, one active run, cache retention, and a report task that keeps failed runs red.
8. **API:** `pdf_status` on papers, a status filter, parsed sections on the detail endpoint, `/papers/stats`.

### Key Learnings

- **Design from real data.** Live arXiv responses showed version suffixes, old-style IDs, HTML error pages and a publishing delay that the reference code didn't handle.
- **Gaps come from the data's timing, not just the scheduler's.** arXiv only lists a paper once it's announced (up to ~3 days later over a weekend), so each run re-fetches an overlapping window.
- **Make every step idempotent, so retries and overlap are free:** upserts, a queue in the database, attempt counts.
- **Isolate failures, but keep the run honest.** One bad PDF is recorded and the batch continues; a failed task still turns the run red.
- **Put heavy dependencies only where they run,** and make hidden downloads fail loudly.
- **Know what each check covers.** Ruff, mypy (including DAG code), tests, Airflow's import check and a live request each caught bugs the others couldn't.

## Project Structure

```
src/            API and pipeline code: config, db, models, schemas, repositories, services, routers
airflow/        Airflow image and the arxiv_ingestion DAG
migrations/     Alembic migrations
scripts/        Developer utilities (seeding, ingesting a date range)
tests/          pytest tests
compose.yaml    All services
```

## Acknowledgements

Inspired by **"Mother of AI: Zero to RAG"** by [Jam With AI](https://jamwithai.dev/). Rebuilt from scratch with my own design decisions.

## License

[MIT](LICENSE)
