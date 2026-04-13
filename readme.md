# RAG App

A domain-specific RAG (Retrieval-Augmented Generation) pipeline over the [Formester](https://formester.com) website, built to evaluate different embedding models for domain-specific retrieval tasks.

The architecture is modular — every component (scraper, chunker, embedder, vector store, generator) is a swappable provider configured via `config/settings.yaml`. Swap a provider by changing one line, no code changes needed.

Built with TDD (red-green) throughout. Runs entirely in Docker — nothing installed natively.

---

## Architecture

```
Scraper → Chunker → Embedder → VectorStore
                                    ↑
                               Query flow:
                    query → Embedder → VectorStore.search → Generator → prompt output
```

All providers implement Python `Protocol` interfaces defined in `providers/protocols.py`. A `ProviderFactory` reads `config/settings.yaml` at startup and wires the right implementations together.

---

## Stack (Phase 1)

| Layer | Provider |
|-------|----------|
| Scraper | trafilatura |
| Chunker | SemanticChunker (blog/integrations), FixedChunker 512-token (features/use-cases) |
| Embedder | sentence-transformers `all-MiniLM-L6-v2` |
| Vector Store | Qdrant (Docker, persistent volume) |
| Generator | PromptPrinter (formats prompt for manual LLM copy-paste) |
| Tests | pytest (unit + integration) |

---

## Scraping Scope

~357 pages from formester.com:

| Section | Count |
|---------|-------|
| `/blog` | 303 |
| `/features` | 42 |
| `/use-case` | 7 |
| `/integrations` | 5 |

---

## Project Structure

```
rag_app/
├── config/
│   └── settings.yaml          # active provider config — swap providers here
├── providers/
│   ├── protocols.py           # Protocol definitions + dataclasses
│   ├── scraper/
│   │   └── trafilatura_provider.py
│   ├── chunker/
│   │   ├── fixed.py           # word-based, configurable size + overlap
│   │   └── semantic.py        # heading/paragraph-based
│   ├── embedder/
│   │   └── sentence_transformer.py
│   ├── vector_store/
│   │   └── qdrant_provider.py
│   └── generator/
│       └── prompt_printer.py  # formats prompt for manual LLM evaluation
├── factory.py                 # reads config, instantiates providers
├── pipeline.py                # orchestrates ingest and query flows
├── tests/
│   ├── unit/                  # no Docker needed — Qdrant runs in-memory
│   └── integration/           # requires docker compose up
├── plans/
│   ├── phase1-spec.md         # approved design spec
│   └── phase1-plan.md         # implementation plan
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Getting Started

**Prerequisites:** Docker Desktop

```bash
# 1. Clone and start the stack
git clone <repo>
cd rag_app
cp .env.example .env
docker compose up -d

# 2. Run unit tests (no ingestion needed)
docker compose run --rm app pytest tests/unit/ -v

# 3. Ingest all ~357 Formester pages
docker compose run --rm app python pipeline.py

# 4. Query — outputs a formatted prompt to stdout for copy-paste into any LLM
docker compose run --rm app python pipeline.py query "How do I add payments to my form?"
```

---

## Running Tests

```bash
# Unit tests only — fast, no Docker Qdrant connection needed
docker compose run --rm app pytest tests/unit/ -v

# Integration tests — requires docker compose up
docker compose run --rm app pytest tests/integration/ -v -m integration

# Full suite
docker compose run --rm app pytest -v
```

Current status: **41/41 tests passing**

---

## Query Output Format

The `PromptPrinterGenerator` formats retrieved context into a single prompt for manual evaluation across different LLMs:

```
=== SYSTEM PROMPT ===
You are a helpful assistant for Formester...

=== CONTEXT (retrieved chunks) ===
<chunk 1 text>

---

<chunk 2 text>
...

=== USER QUERY ===
<your query>
```

Copy the output into Claude, GPT-4, Gemini, or any other model to evaluate retrieval quality.

---

## Swapping Providers

Edit `config/settings.yaml` to switch any provider. Example — swap embedder:

```yaml
embedder:
  provider: sentence-transformers   # change this
  model: all-MiniLM-L6-v2          # and this
```

Then rebuild: `docker compose build && docker compose up -d`

---

## Roadmap

| Phase | Status | Goal |
|-------|--------|------|
| 1 | ✅ Done | Scrape → chunk → embed → store → search → prompt output |
| 2 | Planned | Swap providers via config (new embedders, vector stores, chunkers) |
| 3 | Planned | RAGAS evaluation across provider combinations |
