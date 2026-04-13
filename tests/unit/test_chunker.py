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
    content = (
        "# Intro\n\n"
        "Some intro text here that is definitely long enough to pass the minimum length filter.\n\n"
        "## Features\n\n"
        "Features text is also definitely long enough to pass the minimum length filter too."
    )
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
