# AI Research Assistant

A production-style **RAG (Retrieval-Augmented Generation)** system for AI research papers: it ingests arXiv papers, makes them searchable, and answers questions about them with cited sources, using a local LLM.

## The Problem

Hundreds of new AI papers land on arXiv every week. Keyword search misses papers that are related in meaning, general-purpose chatbots don't know recent work, and reading everything by hand doesn't scale. This project builds a searchable knowledge base of recent papers that you can ask questions and get answers **grounded in the papers themselves**.

**End goal:** daily automated ingestion from arXiv → PDF parsing → hybrid search (BM25 + vectors) → question answering with a local LLM, showing its sources → observability and a simple UI.

## Stack

| Component | Role |
|---|---|
| **FastAPI** | API server (`/health`, `/papers`, `/ask`) |
| **PostgreSQL** | Paper metadata; separate database for Airflow |
| **OpenSearch** + Dashboards | Search engine (keyword + vector) |
| **Ollama** | Local LLM (`llama3.2:1b`) |
| **Apache Airflow 3** | Ingestion pipelines (DAGs) |
| **Docker Compose** | Runs all services locally |
| **uv, ruff, pytest, pre-commit** | Tooling |

## Quick Start

Requires Docker and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env                                   # fill in credentials
make build                                             # build and start all services
docker compose exec ollama ollama pull llama3.2:1b    # one-time model download
uv run python -m scripts.seed_paper                    # add a sample paper
curl localhost:8000/api/v1/health                      # → "status": "ok"
```

| URL | Service |
|---|---|
| `localhost:8000/docs` | API docs |
| `localhost:8080` | Airflow (password: `make airflow-password`) |
| `localhost:5601` | OpenSearch Dashboards |

Other commands: `make dev` (local API with reload), `make test`, `make lint`, `make reset` (wipe all data and rebuild). Run `make help` for the full list.

## Progress

| Stage | Focus | Status |
|---|---|---|
| **1** | Infrastructure: all services running, connected and health-checked | ✅ Done |
| **2** | Data ingestion from arXiv | ⏳ Next |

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

## Project Structure

```
src/            API: config, db, models, schemas, repositories, services, routers
airflow/        Airflow image and DAGs
scripts/        Developer utilities (e.g. seeding)
tests/          pytest tests
compose.yaml    All services
```

## Acknowledgements

Built by following the **"Mother of AI: Zero to RAG"** course by [Jam With AI](https://jamwithai.dev/), rebuilt from scratch with my own design decisions.

## License

[MIT](LICENSE)
