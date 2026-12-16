# AI Research Assistant

A production-style **RAG (Retrieval-Augmented Generation)** system for AI research papers: it ingests arXiv papers, makes them searchable, and answers questions about them with cited sources, using a local LLM.

## The Problem

Hundreds of new AI papers land on arXiv every week. Keyword search misses papers that are related in meaning, general-purpose chatbots don't know recent work, and reading everything by hand doesn't scale. This project builds a searchable knowledge base of recent papers that you can ask questions and get answers **grounded in the papers themselves**.

**End goal:** daily automated ingestion from arXiv → PDF parsing → hybrid search (BM25 + vectors) → question answering with a local LLM, showing its sources → observability and a simple UI.

## Stack

| Component | Role |
|---|---|
| **FastAPI** | API server (`/health`, `/papers`, `/papers/stats`, `/search`, `/ask`, `/ask/stream`) and a minimal question-answering page at `/` |
| **PostgreSQL** | Papers and their parsed content; separate database for Airflow |
| **Apache Airflow 3** | Daily ingestion pipeline (DAG) |
| **Docling** | PDF parsing into sections and tables (runs in Airflow only) |
| **OpenSearch** + Dashboards | Keyword (BM25) search over papers, vector (k-NN) search over their chunks |
| **Ollama** | Local LLM (`llama3.2:3b`) and embedding model (`nomic-embed-text`); runs natively on the host for GPU access (a container is available via `--profile ollama`) |
| **Docker Compose** | Runs all services locally |
| **uv, ruff, mypy, pytest, pre-commit** | Tooling |

## Quick Start

Requires Docker, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) installed natively (`brew install ollama`): Docker on a Mac can't use the GPU, and the LLM is ~50× faster outside it.

```bash
cp .env.example .env                                   # fill in credentials
brew services start ollama                             # native Ollama on localhost:11434 (containers reach it via host.docker.internal)
ollama pull llama3.2:3b                                # one-time model downloads
ollama pull nomic-embed-text
make build                                             # build and start all services
uv run python -m scripts.seed_paper                    # add a sample paper
curl localhost:8000/api/v1/health                      # → "status": "ok"

uv run python -m scripts.ingest_papers --from 2026-09-01                  # fetch one day of cs.AI metadata
docker compose exec airflow airflow dags unpause arxiv_ingestion        # or run the daily pipeline
curl localhost:8000/api/v1/papers/stats                                   # papers by PDF status
curl 'localhost:8000/api/v1/search?q=retrieval+augmented+generation'     # hybrid search (keywords + meaning)
curl 'localhost:8000/api/v1/search?q=GNN&mode=bm25'                      # keyword only; also mode=vector
uv run python -m scripts.reindex                                          # rebuild the paper and chunk indices (no downtime)
curl -X POST localhost:8000/api/v1/ask -H 'Content-Type: application/json' \
     -d '{"question": "How can mixture-of-experts models skip redundant experts?"}'   # an answer with cited papers
open http://localhost:8000                                                # or ask in the browser (streams the answer)
```

The first `make build` takes a while: the Airflow image includes PyTorch and Docling's models (~7.5 GB). The API image stays small (~400 MB) because Docling isn't installed there.

| URL | Service |
|---|---|
| `localhost:8000` | Question-answering page |
| `localhost:8000/docs` | API docs |
| `localhost:8080` | Airflow (password: `make airflow-password`) |
| `localhost:5601` | OpenSearch Dashboards |

Other commands: `make dev` (local API with reload), `make test`, `make lint`, `make check-dags`, `make reset` (wipe all data and rebuild). Run `make help` for the full list.

## Progress

| Stage | Focus | Status |
|---|---|---|
| **1** | Infrastructure: all services running, connected and health-checked | ✅ Done |
| **2** | Data pipeline: daily arXiv ingestion and PDF parsing | ✅ Done |
| **3** | Keyword search: OpenSearch indexing and BM25 retrieval | ✅ Done |
| **4** | Chunking and hybrid search (keyword + vectors) | ✅ Done |
| **5** | Question answering: `/ask` with retrieved chunks and a local LLM, streaming, a minimal UI | ✅ Done |
| **6** | Observability | ⏳ Next |

Commit dates for Stages 2–5 follow a planned weekly schedule, so the history reads as each stage was built step by step.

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
2. **Metadata ingestion:** one idempotent `INSERT … ON CONFLICT` per batch; a new PDF version queues the paper for parsing again.
3. **PDFs:** downloaded through the same rate limiter into an atomic, versioned on-disk cache; parsed by Docling into sections, with tables as Markdown.
4. **Processing queue:** each paper's PDF status (`pending / parsed / failed / skipped`), attempts and last error live in Postgres; one transaction per paper.
5. **Docling only where it runs:** installed in the Airflow image only, CPU-only PyTorch, models baked into the image, runtime downloads blocked.
6. **Daily DAG:** an overlapping 5-day fetch window, retries, timeouts, one active run, cache retention, and a report task that keeps failed runs red.
7. **API:** `pdf_status` on papers, a status filter, parsed sections on the detail endpoint, `/papers/stats`.

#### Schema changes (no migrations, on purpose)

Tables are created at startup with SQLAlchemy's `create_all`. Everything in the database can be rebuilt from arXiv, so a migration tool would add moving parts without protecting anything. When a model changes: drop the table, rebuild the API image (`docker compose up -d --build api`), and re-ingest. Migrations (Alembic) come back once the database holds data that is expensive to recreate (Stage 4 checked embeddings: not yet). An Alembic version of this stage is kept on the `explore_alembic` branch.

### Key Learnings

- **Design from real data.** Live arXiv responses showed version suffixes, old-style IDs, HTML error pages and a publishing delay that the reference code didn't handle.
- **Gaps come from the data's timing, not just the scheduler's.** arXiv only lists a paper once it's announced (up to ~3 days later over a weekend), so each run re-fetches an overlapping window.
- **Make every step idempotent, so retries and overlap are free:** upserts, a queue in the database, attempt counts.
- **Isolate failures, but keep the run honest.** One bad PDF is recorded and the batch continues; a failed task still turns the run red.
- **Put heavy dependencies only where they run,** and make hidden downloads fail loudly.
- **Add tools when the data needs them.** Migrations protect data you can't recreate; for a rebuildable cache they are just overhead.
- **Know what each check covers.** Ruff, mypy (including DAG code), tests, Airflow's import check and a live request each caught bugs the others couldn't.

### Known Gaps

- No Postgres-backed tests yet for the upsert, the queue or processing (current tests cover parsing, the client, the cache and API routing).
- A system-wide failure (e.g. arXiv down) uses up each paper's attempts; a circuit breaker would stop the batch early instead.
- PDFs are size-checked after download rather than streamed.
- Papers whose headings Docling doesn't recognise come out as one large section; Stage 3's chunking will handle them.

### Stage 3: Keyword Search

The daily DAG copies new and changed papers into OpenSearch, and `GET /api/v1/search` ranks them with BM25.

1. **Index design:** a strict mapping (English stemming for title and abstract, none for author names), a versioned index behind the alias `arxiv-papers`.
2. **Sync:** Postgres stays the source of truth. An `indexed_at` column queues papers that are new or changed since they were indexed; each is marked with the version that was read, so a change during indexing is never lost.
3. **Bulk indexing:** a bad document is recorded and the rest go in; one refresh per run.
4. **DAG:** indexing branches off right after ingestion, so a PDF-parsing failure can't stop search from updating.
5. **Rebuilds with no downtime:** `scripts/reindex.py` fills a new index from Postgres, checks the document count, then swaps the alias in one atomic call. A failed rebuild leaves the live index untouched.
6. **Search API:** weighted fields (title over abstract over authors), category and date filters, sort by relevance or date, paging and highlights. Bad input is a 422; a missing index or unreachable OpenSearch is a 503.
7. **Relevance check:** 16 judged queries, scored with precision@5 and MRR. Baseline **P@5 0.62, MRR 0.89**: the bar Stage 4 has to beat. Fuzzy matching and a heavier title boost were tested and rejected.

### Key Learnings

- **Keep one source of truth.** The search index is a copy that can always be rebuilt from Postgres, so it never holds data you can't recreate.
- **A mapping is a schema you can't change in place.** Versioned indices behind an alias make a change a rebuild and a swap.
- **Verify what landed, not what you sent,** before anything goes live. A count check is what makes the atomic swap safe.
- **Check assumptions against the real system.** Analyzer output, bulk error formats and date-range rounding were all tested on OpenSearch before the code relied on them; one assumption turned out wrong.
- **Measure relevance before tuning it.** The judged queries rejected fuzziness with numbers, and showed the limits of keyword search (acronyms, concepts) that vectors should fix.

### Known Gaps

- Every daily ingest marks the whole 5-day window as changed (even unchanged papers), so about 1,000 papers are re-indexed daily: seconds in bulk, but avoidable.
- The relevance judgements were made by an AI model against written criteria, on 16 queries; more queries and human judgements would make small differences meaningful.
- Search covers titles, abstracts and authors only; parsed PDF text arrives with chunking in Stage 4.

### Stage 4: Chunking and Hybrid Search

`/search` now finds papers by meaning as well as by keywords, and its default mode fuses the two.

1. **Chunking:** every paper gets an abstract chunk (from arXiv); parsed PDFs add section chunks. Front matter, references and appendices are dropped, small sections merged, long ones split into ~400-word windows with 50 words of overlap, and Markdown table rules removed.
2. **Local embeddings:** `nomic-embed-text` through Ollama (768 dimensions), chosen over `mxbai-embed-large` by measuring both on the real papers: 3× faster on CPU, fits whole section chunks, better precision. Text too long for the model is an error, never silently cut off.
3. **Chunk index:** a second versioned index behind the alias `arxiv-chunks`. Each chunk carries its paper's fields and its vector (HNSW graph, `lucene` engine, cosine), so category and date filters apply inside the vector search.
4. **One sync queue for both indices:** a paper counts as indexed only when its document and every chunk went in. A paper whose text the model rejects is reported and stays queued instead of failing the run. The DAG indexes again after PDF parsing, so new sections are searchable the same day; the rebuild script rebuilds both indices.
5. **Fusion in the app:** BM25 over papers and k-NN over chunks (collapsed to each paper's best chunk), merged with reciprocal rank fusion. OpenSearch's native hybrid query was tested first: it fuses chunks and silently ignores collapsing, so it can't return one row per paper.
6. **Search API:** `mode=hybrid` (default), `bm25` or `vector`. Vector and hybrid hits show their best-matching chunk and page through a fixed top 100, so pages never repeat or skip. `sort=date` uses BM25. If the embedding model is down, an explicit vector mode is a 503 and the default falls back to BM25 (the response says so).
7. **Relevance check:** the same 16 judged queries. **Hybrid P@5 0.675, MRR 0.875** against BM25's 0.625 / 0.887; vectors alone 0.613 / 0.812. The bar for switching the default was set before scoring.

### Key Learnings

- **Choose models on your own data.** `mxbai-embed-large` looked fine on paper, but its 512-token limit rejected 6 of the 19 section chunks of the one parsed paper; measuring both models on real papers decided it.
- **Words are not tokens.** A Markdown table rule was one "word" to the chunker and hundreds of tokens to the model.
- **Tell bad data apart from a broken system.** One paper the model rejected used to fail every run and block every rebuild; now it is reported and the rest carry on.
- **Test platform features before designing around them.** The native hybrid query looked like the obvious choice until a five-minute probe showed it ignores collapsing.
- **Fusion beats either list alone.** Vectors rescue acronyms and concepts, BM25 holds exact topics, and RRF combines ranks, so their scores never need a common scale.
- **Set the decision rule before the numbers.** With 16 queries a single paper moves precision by 0.0125; a rule written first keeps the reading honest.
- **"Expensive to recreate" is measurable.** Re-embedding everything would take ~80 minutes even if every paper were parsed, and vectors kept in the index can be copied without re-embedding, so migrations are still not needed.

### Known Gaps

- Only 38 of 803 papers have parsed PDFs, so the relevance check mostly compares abstracts; the value of section chunks is understated.
- The hybrid gain is modest (4 more relevant papers in 80) and was judged by an AI model on 16 queries.
- A rebuild always re-embeds; copying vectors with OpenSearch's `_reindex` would make mapping-only changes take minutes.
- A paper the model rejects is retried on every run, with no attempt limit.
- Timings were measured on a shared laptop CPU (no GPU in Docker on a Mac).

### Stage 5: Question Answering

`POST /ask` answers a question from the papers: hybrid search finds passages, a local LLM answers only from them and cites them as `[1]`, `[2]`…, and only the cited papers come back as sources. `/ask/stream` sends the same answer as it is written, and a minimal page at `localhost:8000` uses it.

1. **Measured the LLM before designing for it:** on CPU in Docker a 3B model took 50–100 s per answer (and the 1B model refused and hedged), so Ollama now runs **natively on the host** with GPU access, where `llama3.2:3b` answers in a few seconds (median 4.5 s, max 8 s in the quality check); containers reach it at `host.docker.internal`.
2. **No silently cut prompts:** Ollama's default context is 2,048 tokens and it drops the start of a longer prompt without warning (a test prompt lost its beginning, and the answer came out wrong). `num_ctx` is always set, the prompt is built within a token budget, and a prompt Ollama read as cut becomes an error, not an answer.
3. **Prompt and citations:** the rules sit in the model's system prompt (they were followed better there), passages are numbered with title and section, and a pure function reads citations back, drops numbers pointing at no passage, and keeps only cited papers as sources. An example in the instructions was removed after the model copied it into an unrelated answer.
4. **Honest about gaps:** a fixed refusal sentence when the papers don't cover a question (no LLM call at all if nothing is retrieved), and an `uncited` flag when an answer has no valid citation. A similarity threshold for off-topic questions was measured and rejected: in the test, the model's refusal and the flag already covered every case.
5. **Streaming:** server-sent events: the numbered passages first, then tokens, then exactly `/ask`'s response; a failure after the stream starts is an `error` event. A client that disconnects (or the page's Stop button) makes Ollama stop writing.
6. **Failures:** model unavailable 503, timeout 504, model missing 502; if the embedding model is down, passages come from keyword search and the response says so.
7. **Answer-quality check:** 24 questions (12 answerable, 12 the papers can't answer), answers judged sentence by sentence against the passages the model saw. Answerable answered 10/11, unanswerable without sources 12/13, **citation support 88%** (bar 90%, missed by one citation), coverage 88%, median 4.5 s. Five passages kept over three (three refused two answerable questions).

### Key Learnings

- **Measure the runtime first.** One benchmark on day one turned "which model?" into "where does it run?": the GPU was the difference between 100 s and 3 s.
- **Defaults can lose data silently.** A 131k-context model ran with a 2,048-token window, and nothing reported the cut; only `prompt_eval_count` revealed it.
- **A timeout shorter than a cold start can make it never finish.** Ollama abandons a model load when the client gives up, so a 10 s query timeout turned a 10 s first load into a failure on every attempt.
- **Small models imitate examples, not just formats.** A citation example in the prompt reappeared in an unrelated answer.
- **Make "I don't know" a first-class answer.** A fixed refusal sentence, no sources on refusals and an uncited flag are what make wrong answers visible rather than confident.
- **The status code is gone once a stream starts.** Errors before it are HTTP errors; errors after it must be events, and the client must not treat partial text as final.
- **Untrusted text stays text.** The page builds everything with `textContent`; a test fails if it ever uses `innerHTML`.

### Known Gaps

- Citation support is 88%: the model sometimes bends a passage to fit the question, merges two passages under one number, or cites an unrelated passage for outside knowledge. A larger model, measured with `scripts/eval_ask.py`, is the next thing to try; a second "does passage [n] say this?" check is the fallback.
- Answers sometimes open by repeating a passage's header, and some sentences are left uncited.
- The answer-quality check is 24 questions, one run each, judged by an AI model; only 38 papers have parsed PDFs.
- After 30 idle minutes the model is unloaded, so the next answer takes a few seconds longer (configurable with `GENERATION__KEEP_ALIVE`).
- Single question and answer only: no follow-up questions.

## Project Structure

```
src/            API and pipeline code: config, db, models, schemas, repositories, services, routers; static/ holds the page
airflow/        Airflow image and the arxiv_ingestion DAG
scripts/        Developer utilities (seeding, ingesting a date range, rebuilding the indices, the search and answer-quality checks)
eval/           Judged queries and questions for the search and answer-quality checks, with saved answer runs
tests/          pytest tests
compose.yaml    All services
```

## Acknowledgements

Inspired by **"Mother of AI: Zero to RAG"** by [Jam With AI](https://jamwithai.dev/). Rebuilt from scratch with my own design decisions.

## License

[MIT](LICENSE)
