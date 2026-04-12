# RAG App Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a fully working retrieval pipeline over the Formester website — scrape → chunk → embed → store → search → format prompt for manual LLM evaluation.

**Architecture:** Protocol-based provider pattern (Python `typing.Protocol`) with a `ProviderFactory` that reads `config/settings.yaml` and returns the correct implementation. Every provider is independently testable via dependency injection. The pipeline orchestrates providers without knowing their internals.

**Tech Stack:** Python 3.11, trafilatura, sentence-transformers (all-MiniLM-L6-v2), qdrant-client, pyyaml, pytest, pytest-mock. Full Docker Compose stack (app + qdrant).

---

## File Map

| File | Responsibility |
|------|---------------|
| `Dockerfile` | Python 3.11 app container |
| `docker-compose.yml` | App + Qdrant services |
| `requirements.txt` | All Python dependencies |
| `.env.example` | Template for env vars |
| `pytest.ini` | Test config, integration marker |
| `config/settings.yaml` | Active provider config |
| `providers/protocols.py` | Protocol definitions + dataclasses (Document, Chunk, EmbeddedChunk) |
| `providers/scraper/trafilatura_provider.py` | TrafilaturaProvider |
| `providers/chunker/fixed.py` | FixedChunker (word-based, with overlap) |
| `providers/chunker/semantic.py` | SemanticChunker (heading/paragraph split) |
| `providers/embedder/sentence_transformer.py` | SentenceTransformerEmbedder |
| `providers/vector_store/qdrant_provider.py` | QdrantProvider |
| `providers/generator/prompt_printer.py` | PromptPrinterGenerator |
| `factory.py` | ProviderFactory — reads config, instantiates providers |
| `pipeline.py` | RAGPipeline — orchestrates ingestion and query flows |
| `tests/conftest.py` | Pytest marker registration |
| `tests/unit/test_scraper.py` | Unit tests for TrafilaturaProvider |
| `tests/unit/test_chunker.py` | Unit tests for FixedChunker + SemanticChunker |
| `tests/unit/test_embedder.py` | Unit tests for SentenceTransformerEmbedder |
| `tests/unit/test_vector_store.py` | Unit tests for QdrantProvider (in-memory) |
| `tests/unit/test_generator.py` | Unit tests for PromptPrinterGenerator |
| `tests/unit/test_factory.py` | Unit tests for ProviderFactory |
| `tests/integration/test_pipeline.py` | Integration test: full ingest + query against real Qdrant |

---

## Task 1: Project Scaffolding

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `pytest.ini`
- Create: `config/settings.yaml`
- Create: `tests/conftest.py`
- Create: `providers/__init__.py`, `providers/scraper/__init__.py`, `providers/chunker/__init__.py`, `providers/embedder/__init__.py`, `providers/vector_store/__init__.py`, `providers/generator/__init__.py`

- [ ] **Step 1: Create `Dockerfile`**

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
```

- [ ] **Step 2: Create `docker-compose.yml`**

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

- [ ] **Step 3: Create `requirements.txt`**

```
trafilatura==1.12.0
sentence-transformers==3.3.1
qdrant-client==1.12.1
pyyaml==6.0.2
requests==2.32.3
pytest==8.3.4
pytest-mock==3.14.0
python-dotenv==1.0.1
numpy==1.26.4
```

- [ ] **Step 4: Create `.env.example`**

```
# Copy to .env and fill in values
# Currently no secrets needed for Phase 1 (Qdrant runs locally)
```

- [ ] **Step 5: Create `pytest.ini`**

```ini
[pytest]
testpaths = tests
markers =
    integration: marks tests as integration tests requiring Docker (deselect with '-m "not integration"')
```

- [ ] **Step 6: Create `config/settings.yaml`**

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
  vector_size: 384

generator:
  provider: prompt-printer
```

- [ ] **Step 7: Create `tests/conftest.py`**

```python
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests as integration tests requiring Docker"
    )
```

- [ ] **Step 8: Create all empty `__init__.py` files**

Create empty files at:
- `providers/__init__.py`
- `providers/scraper/__init__.py`
- `providers/chunker/__init__.py`
- `providers/embedder/__init__.py`
- `providers/vector_store/__init__.py`
- `providers/generator/__init__.py`
- `tests/__init__.py`
- `tests/unit/__init__.py`
- `tests/integration/__init__.py`

- [ ] **Step 9: Build the Docker image to verify scaffolding**

```bash
docker compose build
```

Expected: image builds without errors.

- [ ] **Step 10: Commit**

```bash
git init
git add .
git commit -m "chore: project scaffolding — docker, config, pytest"
```

---

## Task 2: Data Models and Protocols

**Files:**
- Create: `providers/protocols.py`

No tests needed — these are plain dataclasses and Protocols (structural types). They are validated implicitly by all other tests.

- [ ] **Step 1: Create `providers/protocols.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Document:
    url: str
    content: str
    section: str  # blog | features | use-case | integrations | other


@dataclass
class Chunk:
    text: str
    source_url: str
    section: str
    chunk_index: int


@dataclass
class EmbeddedChunk:
    chunk: Chunk
    vector: list[float]


class Scraper(Protocol):
    def scrape(self, urls: list[str]) -> list[Document]: ...


class Chunker(Protocol):
    def chunk(self, doc: Document) -> list[Chunk]: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[EmbeddedChunk]) -> None: ...
    def search(self, query_vector: list[float], top_k: int) -> list[Chunk]: ...


class Generator(Protocol):
    def generate(self, query: str, chunks: list[Chunk]) -> str: ...
```

- [ ] **Step 2: Commit**

```bash
git add providers/protocols.py
git commit -m "feat: add data models and provider protocols"
```

---

## Task 3: Generator Provider (PromptPrinter)

**Files:**
- Create: `providers/generator/prompt_printer.py`
- Create: `tests/unit/test_generator.py`

Simplest provider — no external deps. Good first TDD target.

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_generator.py
from providers.generator.prompt_printer import PromptPrinterGenerator
from providers.protocols import Chunk


def _make_chunk(text: str) -> Chunk:
    return Chunk(text=text, source_url="https://formester.com", section="blog", chunk_index=0)


def test_generate_contains_system_prompt():
    gen = PromptPrinterGenerator()
    result = gen.generate("query", [])
    assert "SYSTEM PROMPT" in result


def test_generate_contains_user_query():
    gen = PromptPrinterGenerator()
    result = gen.generate("How do I embed a form?", [])
    assert "How do I embed a form?" in result


def test_generate_contains_chunk_text():
    gen = PromptPrinterGenerator()
    chunks = [_make_chunk("Forms can be embedded on any site.")]
    result = gen.generate("query", chunks)
    assert "Forms can be embedded on any site." in result


def test_generate_multiple_chunks_separated_by_divider():
    gen = PromptPrinterGenerator()
    chunks = [_make_chunk("First chunk."), _make_chunk("Second chunk.")]
    result = gen.generate("query", chunks)
    assert "---" in result
    assert "First chunk." in result
    assert "Second chunk." in result


def test_generate_returns_string():
    gen = PromptPrinterGenerator()
    result = gen.generate("query", [])
    assert isinstance(result, str)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_generator.py -v
```

Expected: `ModuleNotFoundError: No module named 'providers.generator.prompt_printer'`

- [ ] **Step 3: Implement `providers/generator/prompt_printer.py`**

```python
from providers.protocols import Chunk

_SYSTEM_PROMPT = (
    "You are a helpful assistant for Formester, a powerful form building platform. "
    "Answer the user's question using only the provided context. "
    "If the context does not contain enough information, say so clearly."
)


class PromptPrinterGenerator:
    def generate(self, query: str, chunks: list[Chunk]) -> str:
        context = "\n\n---\n\n".join(c.text for c in chunks)
        prompt = (
            f"=== SYSTEM PROMPT ===\n{_SYSTEM_PROMPT}\n\n"
            f"=== CONTEXT (retrieved chunks) ===\n{context}\n\n"
            f"=== USER QUERY ===\n{query}"
        )
        print(prompt)
        return prompt
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_generator.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add providers/generator/prompt_printer.py tests/unit/test_generator.py
git commit -m "feat: add PromptPrinterGenerator with tests"
```

---

## Task 4: Chunker Providers

**Files:**
- Create: `providers/chunker/fixed.py`
- Create: `providers/chunker/semantic.py`
- Create: `tests/unit/test_chunker.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_chunker.py
import pytest
from providers.protocols import Document
from providers.chunker.fixed import FixedChunker
from providers.chunker.semantic import SemanticChunker


def _doc(content: str, section: str = "blog") -> Document:
    return Document(url="https://formester.com/blog/test", content=content, section=section)


# --- FixedChunker ---

def test_fixed_chunker_produces_multiple_chunks_for_long_content():
    doc = _doc(" ".join([f"word{i}" for i in range(600)]))
    chunks = FixedChunker(chunk_size=512, overlap=50).chunk(doc)
    assert len(chunks) >= 2


def test_fixed_chunker_single_chunk_for_short_content():
    doc = _doc(" ".join(["word"] * 100))
    chunks = FixedChunker(chunk_size=512, overlap=50).chunk(doc)
    assert len(chunks) == 1


def test_fixed_chunker_chunk_metadata():
    doc = _doc(" ".join(["word"] * 100), section="features")
    chunks = FixedChunker(chunk_size=512, overlap=50).chunk(doc)
    assert chunks[0].source_url == doc.url
    assert chunks[0].section == "features"
    assert chunks[0].chunk_index == 0


def test_fixed_chunker_overlap_carries_words_into_next_chunk():
    words = [f"w{i}" for i in range(600)]
    doc = _doc(" ".join(words))
    chunks = FixedChunker(chunk_size=512, overlap=50).chunk(doc)
    # Second chunk starts at word 462 (512 - 50)
    assert "w462" in chunks[1].text


def test_fixed_chunker_indexes_increment():
    doc = _doc(" ".join(["word"] * 600))
    chunks = FixedChunker(chunk_size=512, overlap=50).chunk(doc)
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i


# --- SemanticChunker ---

def test_semantic_chunker_splits_on_headings():
    content = "# Intro\n\nSome intro text here that is long enough.\n\n## Features\n\nFeatures text is also long enough to count."
    chunks = SemanticChunker().chunk(_doc(content))
    assert len(chunks) >= 2


def test_semantic_chunker_skips_tiny_fragments():
    content = "# Title\n\n\n## Empty\n\n\nActual content that is long enough to be kept as a chunk and not filtered out."
    chunks = SemanticChunker().chunk(_doc(content))
    for chunk in chunks:
        assert len(chunk.text) >= 50


def test_semantic_chunker_chunk_metadata():
    content = "# Heading\n\nThis is a paragraph with enough content to pass the minimum length filter."
    doc = _doc(content, section="integrations")
    chunks = SemanticChunker().chunk(doc)
    assert chunks[0].source_url == doc.url
    assert chunks[0].section == "integrations"


def test_semantic_chunker_indexes_increment():
    content = "# Section One\n\nContent for section one that is long enough to not be filtered.\n\n# Section Two\n\nContent for section two that is also long enough to pass."
    chunks = SemanticChunker().chunk(_doc(content))
    for i, chunk in enumerate(chunks):
        assert chunk.chunk_index == i
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_chunker.py -v
```

Expected: `ModuleNotFoundError` for both chunker modules.

- [ ] **Step 3: Implement `providers/chunker/fixed.py`**

```python
from providers.protocols import Chunk, Document


class FixedChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        words = doc.content.split()
        chunks: list[Chunk] = []
        start = 0
        index = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            text = " ".join(words[start:end])
            chunks.append(Chunk(
                text=text,
                source_url=doc.url,
                section=doc.section,
                chunk_index=index,
            ))
            start += self.chunk_size - self.overlap
            index += 1
        return chunks
```

- [ ] **Step 4: Implement `providers/chunker/semantic.py`**

```python
import re
from providers.protocols import Chunk, Document

_MIN_CHUNK_LENGTH = 50


class SemanticChunker:
    def chunk(self, doc: Document) -> list[Chunk]:
        # Split on markdown headings or double newlines
        raw_sections = re.split(r'\n#{1,6} |\n\n', doc.content)
        chunks: list[Chunk] = []
        index = 0
        for section in raw_sections:
            text = section.strip()
            if len(text) < _MIN_CHUNK_LENGTH:
                continue
            chunks.append(Chunk(
                text=text,
                source_url=doc.url,
                section=doc.section,
                chunk_index=index,
            ))
            index += 1
        return chunks
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_chunker.py -v
```

Expected: 10 passed.

- [ ] **Step 6: Commit**

```bash
git add providers/chunker/fixed.py providers/chunker/semantic.py tests/unit/test_chunker.py
git commit -m "feat: add FixedChunker and SemanticChunker with tests"
```

---

## Task 5: Scraper Provider

**Files:**
- Create: `providers/scraper/trafilatura_provider.py`
- Create: `tests/unit/test_scraper.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_scraper.py
from unittest.mock import patch
from providers.scraper.trafilatura_provider import TrafilaturaProvider
from providers.protocols import Document


def test_scrape_returns_documents():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html><body>content</body></html>"
        mock_extract.return_value = "# Formester Features\n\nBuild forms easily."
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].content == "# Formester Features\n\nBuild forms easily."
    assert docs[0].url == "https://formester.com/features/forms"


def test_scrape_skips_urls_where_fetch_returns_none():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch:
        mock_fetch.return_value = None
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert docs == []


def test_scrape_skips_urls_where_extract_returns_none():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html></html>"
        mock_extract.return_value = None
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert docs == []


def test_scrape_handles_multiple_urls():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html><body>ok</body></html>"
        mock_extract.return_value = "Some content long enough."
        docs = provider.scrape([
            "https://formester.com/blog/post-1",
            "https://formester.com/blog/post-2",
        ])
    assert len(docs) == 2


def test_section_detection_blog():
    assert TrafilaturaProvider()._get_section("https://formester.com/blog/post") == "blog"


def test_section_detection_features():
    assert TrafilaturaProvider()._get_section("https://formester.com/features/payments") == "features"


def test_section_detection_use_case():
    assert TrafilaturaProvider()._get_section("https://formester.com/use-case/hr") == "use-case"


def test_section_detection_integrations():
    assert TrafilaturaProvider()._get_section("https://formester.com/integrations/slack") == "integrations"


def test_section_detection_unknown_defaults_to_other():
    assert TrafilaturaProvider()._get_section("https://formester.com/pricing") == "other"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_scraper.py -v
```

Expected: `ModuleNotFoundError: No module named 'providers.scraper.trafilatura_provider'`

- [ ] **Step 3: Implement `providers/scraper/trafilatura_provider.py`**

```python
import trafilatura
from providers.protocols import Document

_SECTION_PREFIXES = {
    "/blog": "blog",
    "/features": "features",
    "/use-case": "use-case",
    "/integrations": "integrations",
}


class TrafilaturaProvider:
    def scrape(self, urls: list[str]) -> list[Document]:
        documents: list[Document] = []
        for url in urls:
            downloaded = trafilatura.fetch_url(url)
            if downloaded is None:
                continue
            content = trafilatura.extract(downloaded, output_format="markdown")
            if content is None:
                continue
            documents.append(Document(
                url=url,
                content=content,
                section=self._get_section(url),
            ))
        return documents

    def _get_section(self, url: str) -> str:
        path = url.replace("https://formester.com", "")
        for prefix, section in _SECTION_PREFIXES.items():
            if path.startswith(prefix):
                return section
        return "other"
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_scraper.py -v
```

Expected: 9 passed.

- [ ] **Step 5: Commit**

```bash
git add providers/scraper/trafilatura_provider.py tests/unit/test_scraper.py
git commit -m "feat: add TrafilaturaProvider with tests"
```

---

## Task 6: Embedder Provider

**Files:**
- Create: `providers/embedder/sentence_transformer.py`
- Create: `tests/unit/test_embedder.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_embedder.py
from unittest.mock import patch, MagicMock
import numpy as np
from providers.embedder.sentence_transformer import SentenceTransformerEmbedder


def _make_embedder(vector_size: int = 384):
    with patch("providers.embedder.sentence_transformer.SentenceTransformer") as MockModel:
        mock_instance = MagicMock()
        mock_instance.encode.return_value = np.zeros((1, vector_size))
        MockModel.return_value = mock_instance
        embedder = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")
    embedder._model = mock_instance
    return embedder


def test_embed_returns_list_of_vectors():
    embedder = _make_embedder()
    embedder._model.encode.return_value = np.zeros((2, 384))
    result = embedder.embed(["hello", "world"])
    assert len(result) == 2


def test_embed_vector_has_correct_dimensions():
    embedder = _make_embedder()
    embedder._model.encode.return_value = np.zeros((1, 384))
    result = embedder.embed(["hello"])
    assert len(result[0]) == 384


def test_embed_returns_floats():
    embedder = _make_embedder()
    embedder._model.encode.return_value = np.array([[0.1, 0.2, 0.3] + [0.0] * 381])
    result = embedder.embed(["hello"])
    assert all(isinstance(v, float) for v in result[0])


def test_embed_empty_list_returns_empty():
    embedder = _make_embedder()
    embedder._model.encode.return_value = np.zeros((0, 384))
    result = embedder.embed([])
    assert result == []
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_embedder.py -v
```

Expected: `ModuleNotFoundError: No module named 'providers.embedder.sentence_transformer'`

- [ ] **Step 3: Implement `providers/embedder/sentence_transformer.py`**

```python
from sentence_transformers import SentenceTransformer


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        embeddings = self._model.encode(texts)
        return [e.tolist() for e in embeddings]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_embedder.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add providers/embedder/sentence_transformer.py tests/unit/test_embedder.py
git commit -m "feat: add SentenceTransformerEmbedder with tests"
```

---

## Task 7: Vector Store Provider

**Files:**
- Create: `providers/vector_store/qdrant_provider.py`
- Create: `tests/unit/test_vector_store.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_vector_store.py
import pytest
from qdrant_client import QdrantClient
from providers.vector_store.qdrant_provider import QdrantProvider
from providers.protocols import Chunk, EmbeddedChunk

_VECTOR_SIZE = 384


@pytest.fixture
def store():
    client = QdrantClient(":memory:")
    return QdrantProvider(collection="test", vector_size=_VECTOR_SIZE, _client=client)


def _embedded(text: str, vector_val: float = 0.1, index: int = 0) -> EmbeddedChunk:
    chunk = Chunk(
        text=text,
        source_url="https://formester.com",
        section="blog",
        chunk_index=index,
    )
    return EmbeddedChunk(chunk=chunk, vector=[vector_val] * _VECTOR_SIZE)


def test_upsert_and_search_returns_matching_chunk(store):
    store.upsert([_embedded("Formester helps build forms", vector_val=0.1)])
    results = store.search([0.1] * _VECTOR_SIZE, top_k=1)
    assert len(results) == 1
    assert results[0].text == "Formester helps build forms"


def test_search_returns_at_most_top_k(store):
    store.upsert([_embedded(f"chunk {i}", vector_val=float(i) / 10, index=i) for i in range(5)])
    results = store.search([0.1] * _VECTOR_SIZE, top_k=3)
    assert len(results) == 3


def test_upserted_chunk_metadata_preserved(store):
    chunk = Chunk(text="Some text.", source_url="https://formester.com/blog/x", section="blog", chunk_index=2)
    store.upsert([EmbeddedChunk(chunk=chunk, vector=[0.5] * _VECTOR_SIZE)])
    results = store.search([0.5] * _VECTOR_SIZE, top_k=1)
    assert results[0].source_url == "https://formester.com/blog/x"
    assert results[0].section == "blog"
    assert results[0].chunk_index == 2


def test_empty_upsert_does_not_raise(store):
    store.upsert([])  # should not raise
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_vector_store.py -v
```

Expected: `ModuleNotFoundError: No module named 'providers.vector_store.qdrant_provider'`

- [ ] **Step 3: Implement `providers/vector_store/qdrant_provider.py`**

```python
import uuid
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from providers.protocols import Chunk, EmbeddedChunk


class QdrantProvider:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection: str = "formester",
        vector_size: int = 384,
        _client: QdrantClient | None = None,
    ):
        self.client = _client if _client is not None else QdrantClient(host=host, port=port)
        self.collection = collection
        self._ensure_collection(vector_size)

    def _ensure_collection(self, vector_size: int) -> None:
        existing = {c.name for c in self.client.get_collections().collections}
        if self.collection not in existing:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )

    def upsert(self, chunks: list[EmbeddedChunk]) -> None:
        if not chunks:
            return
        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=chunk.vector,
                payload={
                    "text": chunk.chunk.text,
                    "source_url": chunk.chunk.source_url,
                    "section": chunk.chunk.section,
                    "chunk_index": chunk.chunk.chunk_index,
                },
            )
            for chunk in chunks
        ]
        self.client.upsert(collection_name=self.collection, points=points)

    def search(self, query_vector: list[float], top_k: int = 5) -> list[Chunk]:
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
        )
        return [
            Chunk(
                text=r.payload["text"],
                source_url=r.payload["source_url"],
                section=r.payload["section"],
                chunk_index=r.payload["chunk_index"],
            )
            for r in results
        ]
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_vector_store.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add providers/vector_store/qdrant_provider.py tests/unit/test_vector_store.py
git commit -m "feat: add QdrantProvider with tests (in-memory)"
```

---

## Task 8: Factory

**Files:**
- Create: `factory.py`
- Create: `tests/unit/test_factory.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/unit/test_factory.py
import pytest
from unittest.mock import patch, MagicMock
from factory import ProviderFactory
from providers.scraper.trafilatura_provider import TrafilaturaProvider
from providers.chunker.fixed import FixedChunker
from providers.chunker.semantic import SemanticChunker
from providers.embedder.sentence_transformer import SentenceTransformerEmbedder
from providers.generator.prompt_printer import PromptPrinterGenerator
from providers.vector_store.qdrant_provider import QdrantProvider


@pytest.fixture
def factory(tmp_path):
    config = """\
scraper:
  provider: trafilatura
  sections: [blog, features, use-case, integrations]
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
  host: localhost
  port: 6333
  collection: test
  vector_size: 384
generator:
  provider: prompt-printer
"""
    config_file = tmp_path / "settings.yaml"
    config_file.write_text(config)
    with patch("providers.embedder.sentence_transformer.SentenceTransformer"):
        return ProviderFactory(str(config_file))


def test_get_scraper_returns_trafilatura(factory):
    assert isinstance(factory.get_scraper(), TrafilaturaProvider)


def test_get_chunker_blog_returns_semantic(factory):
    assert isinstance(factory.get_chunker("blog"), SemanticChunker)


def test_get_chunker_features_returns_fixed(factory):
    chunker = factory.get_chunker("features")
    assert isinstance(chunker, FixedChunker)
    assert chunker.chunk_size == 512
    assert chunker.overlap == 50


def test_get_generator_returns_prompt_printer(factory):
    assert isinstance(factory.get_generator(), PromptPrinterGenerator)


def test_get_embedder_returns_sentence_transformer(factory):
    assert isinstance(factory.get_embedder(), SentenceTransformerEmbedder)


def test_get_vector_store_returns_qdrant(factory):
    with patch("providers.vector_store.qdrant_provider.QdrantClient") as MockClient:
        mock_client = MagicMock()
        mock_client.get_collections.return_value.collections = []
        MockClient.return_value = mock_client
        store = factory.get_vector_store()
    assert isinstance(store, QdrantProvider)


def test_unknown_scraper_raises(factory):
    factory.config["scraper"]["provider"] = "unknown"
    with pytest.raises(ValueError, match="Unknown scraper provider"):
        factory.get_scraper()


def test_unknown_chunker_raises(factory):
    factory.config["chunker"]["blog"]["provider"] = "unknown"
    with pytest.raises(ValueError, match="Unknown chunker provider"):
        factory.get_chunker("blog")
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
docker compose run app pytest tests/unit/test_factory.py -v
```

Expected: `ModuleNotFoundError: No module named 'factory'`

- [ ] **Step 3: Implement `factory.py`**

```python
import yaml
from providers.scraper.trafilatura_provider import TrafilaturaProvider
from providers.chunker.fixed import FixedChunker
from providers.chunker.semantic import SemanticChunker
from providers.embedder.sentence_transformer import SentenceTransformerEmbedder
from providers.vector_store.qdrant_provider import QdrantProvider
from providers.generator.prompt_printer import PromptPrinterGenerator


class ProviderFactory:
    def __init__(self, config_path: str = "config/settings.yaml"):
        with open(config_path) as f:
            self.config: dict = yaml.safe_load(f)

    def get_scraper(self) -> TrafilaturaProvider:
        provider = self.config["scraper"]["provider"]
        if provider == "trafilatura":
            return TrafilaturaProvider()
        raise ValueError(f"Unknown scraper provider: {provider}")

    def get_chunker(self, section: str) -> FixedChunker | SemanticChunker:
        cfg = self.config["chunker"].get(section, {"provider": "semantic"})
        provider = cfg["provider"]
        if provider == "fixed":
            return FixedChunker(
                chunk_size=cfg.get("chunk_size", 512),
                overlap=cfg.get("overlap", 50),
            )
        if provider == "semantic":
            return SemanticChunker()
        raise ValueError(f"Unknown chunker provider: {provider}")

    def get_embedder(self) -> SentenceTransformerEmbedder:
        cfg = self.config["embedder"]
        if cfg["provider"] == "sentence-transformers":
            return SentenceTransformerEmbedder(model_name=cfg["model"])
        raise ValueError(f"Unknown embedder provider: {cfg['provider']}")

    def get_vector_store(self) -> QdrantProvider:
        cfg = self.config["vector_store"]
        if cfg["provider"] == "qdrant":
            return QdrantProvider(
                host=cfg["host"],
                port=cfg["port"],
                collection=cfg["collection"],
                vector_size=cfg.get("vector_size", 384),
            )
        raise ValueError(f"Unknown vector store provider: {cfg['provider']}")

    def get_generator(self) -> PromptPrinterGenerator:
        cfg = self.config["generator"]
        if cfg["provider"] == "prompt-printer":
            return PromptPrinterGenerator()
        raise ValueError(f"Unknown generator provider: {cfg['provider']}")
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
docker compose run app pytest tests/unit/test_factory.py -v
```

Expected: 8 passed.

- [ ] **Step 5: Run all unit tests to check for regressions**

```bash
docker compose run app pytest tests/unit/ -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add factory.py tests/unit/test_factory.py
git commit -m "feat: add ProviderFactory with tests"
```

---

## Task 9: Pipeline

**Files:**
- Create: `pipeline.py`

No unit tests for the pipeline — it is an orchestrator that wires providers together. It is covered by the integration test in Task 10.

- [ ] **Step 1: Implement `pipeline.py`**

```python
from __future__ import annotations
import requests
import sys
from xml.etree import ElementTree

from factory import ProviderFactory
from providers.protocols import EmbeddedChunk


class RAGPipeline:
    def __init__(self, config_path: str = "config/settings.yaml"):
        self._factory = ProviderFactory(config_path)
        self._config = self._factory.config
        self._embedder = self._factory.get_embedder()
        self._vector_store = self._factory.get_vector_store()
        self._generator = self._factory.get_generator()

    def get_urls_from_sitemap(self) -> list[str]:
        sections = self._config["scraper"]["sections"]
        resp = requests.get("https://formester.com/sitemap.xml", timeout=30)
        resp.raise_for_status()
        root = ElementTree.fromstring(resp.content)
        ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        all_urls = [loc.text for loc in root.findall(".//sm:loc", ns) if loc.text]
        return [
            url for url in all_urls
            if any(f"/{section}" in url for section in sections)
        ]

    def ingest(self, urls: list[str] | None = None) -> None:
        if urls is None:
            urls = self.get_urls_from_sitemap()
        scraper = self._factory.get_scraper()
        documents = scraper.scrape(urls)
        for doc in documents:
            chunker = self._factory.get_chunker(doc.section)
            chunks = chunker.chunk(doc)
            if not chunks:
                continue
            texts = [c.text for c in chunks]
            vectors = self._embedder.embed(texts)
            embedded = [
                EmbeddedChunk(chunk=chunk, vector=vector)
                for chunk, vector in zip(chunks, vectors)
            ]
            self._vector_store.upsert(embedded)
            print(f"Ingested {len(chunks)} chunks from {doc.url}")

    def query(self, query: str, top_k: int = 5) -> str:
        query_vector = self._embedder.embed([query])[0]
        chunks = self._vector_store.search(query_vector, top_k=top_k)
        return self._generator.generate(query, chunks)


if __name__ == "__main__":
    pipeline = RAGPipeline()
    if len(sys.argv) > 1 and sys.argv[1] == "query":
        user_query = " ".join(sys.argv[2:])
        pipeline.query(user_query)
    else:
        print("Starting ingestion from sitemap...")
        pipeline.ingest()
        print("Ingestion complete.")
```

- [ ] **Step 2: Commit**

```bash
git add pipeline.py
git commit -m "feat: add RAGPipeline orchestrator"
```

---

## Task 10: Integration Test

**Files:**
- Create: `tests/integration/test_pipeline.py`

Requires Docker stack to be running (`docker compose up`).

- [ ] **Step 1: Write the integration test**

```python
# tests/integration/test_pipeline.py
import pytest
from pipeline import RAGPipeline


@pytest.mark.integration
def test_ingest_and_query_returns_formatted_prompt():
    """
    Scrapes 2 real Formester pages, ingests into Qdrant, runs a query,
    and asserts the generator returns a properly formatted prompt.
    """
    pipeline = RAGPipeline()
    test_urls = [
        "https://formester.com/features/forms",
        "https://formester.com/features/payments",
    ]
    pipeline.ingest(urls=test_urls)
    result = pipeline.query("What features does Formester offer?", top_k=3)
    assert "SYSTEM PROMPT" in result
    assert "CONTEXT" in result
    assert "USER QUERY" in result
    assert "What features does Formester offer?" in result


@pytest.mark.integration
def test_query_with_no_matching_content_still_returns_prompt():
    pipeline = RAGPipeline()
    # Query without ingesting — Qdrant collection may be empty or have prior data
    result = pipeline.query("totally unrelated query xyz123", top_k=3)
    # Should still return a formatted prompt (generator handles empty chunks)
    assert "SYSTEM PROMPT" in result
    assert "USER QUERY" in result
```

- [ ] **Step 2: Start the Docker stack**

```bash
docker compose up -d
```

- [ ] **Step 3: Run the integration tests**

```bash
docker compose run app pytest tests/integration/ -v -m integration
```

Expected: 2 passed. (First test may take 30-60s while scraping + embedding.)

- [ ] **Step 4: Run only unit tests to confirm they still pass independently**

```bash
docker compose run app pytest tests/unit/ -v
```

Expected: all pass (no Docker Qdrant connection needed).

- [ ] **Step 5: Commit**

```bash
git add tests/integration/test_pipeline.py
git commit -m "feat: add integration test for full ingest+query pipeline"
```

---

## Verification

After all tasks are complete, run the full test suite:

```bash
# Unit only (no Docker stack required)
docker compose run app pytest tests/unit/ -v

# All tests (requires docker compose up)
docker compose up -d
docker compose run app pytest -v

# Manual end-to-end run
docker compose run app python pipeline.py query "How do I add a payment form?"
```

The query command prints a formatted prompt to stdout — copy it into any LLM (Claude, GPT-4, etc.) to evaluate retrieval quality.
