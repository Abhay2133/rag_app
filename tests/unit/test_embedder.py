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
