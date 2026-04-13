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
