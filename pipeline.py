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
