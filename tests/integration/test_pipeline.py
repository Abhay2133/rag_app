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
def test_query_without_prior_ingestion_still_returns_prompt():
    """
    Queries Qdrant without ingesting first — collection may be empty.
    Generator should still return a valid formatted prompt.
    """
    pipeline = RAGPipeline()
    result = pipeline.query("totally unrelated query xyz123", top_k=3)
    assert "SYSTEM PROMPT" in result
    assert "USER QUERY" in result
