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
