from __future__ import annotations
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
