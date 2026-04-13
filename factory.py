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
