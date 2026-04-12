# RAG App — Phase 1 Design Spec

## Context

Building a domain-specific RAG (Retrieval-Augmented Generation) pipeline over the Formester website
(formester.com). The goal of Phase 1 is a fully working retrieval pipeline: scrape → chunk → embed →
store → search → format prompt. No live LLM calls in Phase 1 — the generator outputs a formatted
prompt for manual copy-paste evaluation across different AI models.

The architecture is designed for modularity from the start (factory pattern + Python Protocols) so
that every provider (scraper, chunker, embedder, vector store, generator) can be swapped by changing
one line in `settings.yaml`. This sets up Phase 2 (swap providers) and Phase 3 (RAGAS evaluation)
without rework.

TDD (red-green) with pytest throughout. Entire stack runs in Docker — nothing installed natively.

---

## Tech Stack

- **Language:** Python 3.11
- **Scraper:** trafilatura
- **Embedder:** sentence-transformers (`all-MiniLM-L6-v2`)
- **Chunker:** semantic (paragraph/heading-based) for blog/integrations; fixed-size (512 tokens, 50
  overlap) for features/use-cases
- **Vector Store:** Qdrant (Docker, persistent volume)
- **Generator:** PromptPrinter (formats system prompt + chunks + query for manual testing)
- **Testing:** pytest (unit + integration)
- **Infrastructure:** Docker Compose (app + qdrant services)

---

## Project Structure

```
rag_app/
├── config/
│   └── settings.yaml
├── providers/
│   ├── protocols.py
│   ├── scraper/
│   │   ├── __init__.py
│   │   └── trafilatura.py
│   ├── chunker/
│   │   ├── __init__.py
│   │   ├── fixed.py
│   │   └── semantic.py
│   ├── embedder/
│   │   ├── __init__.py
│   │   └── sentence_transformer.py
│   ├── vector_store/
│   │   ├── __init__.py
│   │   └── qdrant.py
│   └── generator/
│       ├── __init__.py
│       └── prompt_printer.py
├── factory.py
├── pipeline.py
├── tests/
│   ├── unit/
│   │   ├── test_scraper.py
│   │   ├── test_chunker.py
│   │   ├── test_embedder.py
│   │   ├── test_vector_store.py
│   │   └── test_generator.py
│   └── integration/
│       └── test_pipeline.py
├── Dockerfile
├── docker-compose.yml
├── .env
├── requirements.txt
└── readme.md
```

---

## Protocols (`providers/protocols.py`)

```python
class Scraper(Protocol):
    def scrape(self, urls: list[str]) -> list[Document]: ...

class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...

class Embedder(Protocol):
    def embed(self, chunks: list[Chunk]) -> list[EmbeddedChunk]: ...

class VectorStore(Protocol):
    def upsert(self, chunks: list[EmbeddedChunk]) -> None: ...
    def search(self, query_embedding: list[float], top_k: int) -> list[Chunk]: ...

class Generator(Protocol):
    def generate(self, query: str, chunks: list[Chunk]) -> str: ...
```

---

## Data Models (plain dataclasses)

- `Document` — url, markdown content, section (blog/features/use-case/integrations)
- `Chunk` — text, metadata (source url, section, chunk index)
- `EmbeddedChunk` — chunk + vector (list[float])

---

## Pipeline Flow

**Ingestion:**
```
sitemap URLs
  → filter by section (blog, features, use-case, integrations) → ~357 URLs
  → Scraper.scrape() → list[Document]
  → Chunker.chunk() (per content type) → list[Chunk]
  → Embedder.embed() → list[EmbeddedChunk]
  → VectorStore.upsert()
```

**Query:**
```
user query string
  → Embedder.embed([query_chunk]) → query vector
  → VectorStore.search(query_vector, top_k=5) → list[Chunk]
  → Generator.generate(query, chunks) → formatted prompt string (printed to stdout)
```

---

## Generator — PromptPrinter

Formats and prints the full prompt for manual copy-paste into any LLM UI:

```
=== SYSTEM PROMPT ===
You are a helpful assistant for Formester...

=== CONTEXT (retrieved chunks) ===
<chunk 1 text>
---
<chunk 2 text>
...

=== USER QUERY ===
<user query>
```

Returns the formatted string. No HTTP calls made.

---

## Configuration (`config/settings.yaml`)

```yaml
scraper:
  provider: trafilatura
  sections:
    - blog
    - features
    - use-case
    - integrations

chunker:
  blog:
    provider: semantic
  features:
    provider: fixed
    chunk_size: 512
    overlap: 50
  use-case:
    provider: fixed
    chunk_size: 512
    overlap: 50
  integrations:
    provider: semantic

embedder:
  provider: sentence-transformers
  model: all-MiniLM-L6-v2

vector_store:
  provider: qdrant
  host: qdrant
  port: 6333
  collection: formester

generator:
  provider: prompt-printer
```

---

## Docker Setup

**`docker-compose.yml`:**
```yaml
services:
  app:
    build: .
    volumes:
      - .:/app
    env_file: .env
    depends_on:
      - qdrant

  qdrant:
    image: qdrant/qdrant
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

**`Dockerfile`:**
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
```

**Developer commands:**
```bash
docker compose up                          # start stack
docker compose run app pytest tests/unit/  # unit tests (no Qdrant needed)
docker compose run app pytest              # all tests
docker compose run app python pipeline.py  # run ingestion pipeline
```

---

## Testing Strategy (TDD — red-green)

**Unit tests** (`tests/unit/`) — no external services:
- `test_scraper.py` — mock HTTP responses, assert `Document` shape
- `test_chunker.py` — raw markdown in, assert chunk count and boundaries
- `test_embedder.py` — mock model, assert vector dimensions
- `test_vector_store.py` — Qdrant in-memory mode
- `test_generator.py` — assert formatted prompt contains system prompt, chunks, query

**Integration tests** (`tests/integration/`) — requires Docker stack:
- `test_pipeline.py` — scrape 5 real URLs, chunk, embed, upsert to Qdrant, run a search query,
  assert results returned, run generator and assert prompt output

Integration tests marked with `@pytest.mark.integration`.

---

## Scraping Scope

- Source: `https://formester.com/sitemap.xml`
- Sections: `/blog` (303), `/features` (42), `/use-case` (7), `/integrations` (5) = ~357 pages
- Tool: trafilatura (strips nav/footer, outputs clean markdown)

---

## Phase Roadmap

| Phase | Goal |
|-------|------|
| 1 (this spec) | Scrape → chunk → embed → store → search → prompt output |
| 2 | Swap providers via config (new embedders, vector stores, chunkers) |
| 3 | RAGAS evaluation across provider combinations |

---

## How to Resume

When starting a new session, tell Claude:
> "Read `plans/phase1-spec.md` and continue building the RAG app Phase 1."

The spec is the full source of truth. No prior conversation context needed.
