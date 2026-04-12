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
