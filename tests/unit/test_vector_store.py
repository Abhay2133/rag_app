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
