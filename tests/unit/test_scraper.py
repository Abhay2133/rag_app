from unittest.mock import patch
from providers.scraper.trafilatura_provider import TrafilaturaProvider
from providers.protocols import Document


def test_scrape_returns_documents():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html><body>content</body></html>"
        mock_extract.return_value = "# Formester Features\n\nBuild forms easily."
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert len(docs) == 1
    assert isinstance(docs[0], Document)
    assert docs[0].content == "# Formester Features\n\nBuild forms easily."
    assert docs[0].url == "https://formester.com/features/forms"


def test_scrape_skips_urls_where_fetch_returns_none():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch:
        mock_fetch.return_value = None
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert docs == []


def test_scrape_skips_urls_where_extract_returns_none():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html></html>"
        mock_extract.return_value = None
        docs = provider.scrape(["https://formester.com/features/forms"])
    assert docs == []


def test_scrape_handles_multiple_urls():
    provider = TrafilaturaProvider()
    with patch("providers.scraper.trafilatura_provider.trafilatura.fetch_url") as mock_fetch, \
         patch("providers.scraper.trafilatura_provider.trafilatura.extract") as mock_extract:
        mock_fetch.return_value = "<html><body>ok</body></html>"
        mock_extract.return_value = "Some content long enough."
        docs = provider.scrape([
            "https://formester.com/blog/post-1",
            "https://formester.com/blog/post-2",
        ])
    assert len(docs) == 2


def test_section_detection_blog():
    assert TrafilaturaProvider()._get_section("https://formester.com/blog/post") == "blog"


def test_section_detection_features():
    assert TrafilaturaProvider()._get_section("https://formester.com/features/payments") == "features"


def test_section_detection_use_case():
    assert TrafilaturaProvider()._get_section("https://formester.com/use-case/hr") == "use-case"


def test_section_detection_integrations():
    assert TrafilaturaProvider()._get_section("https://formester.com/integrations/slack") == "integrations"


def test_section_detection_unknown_defaults_to_other():
    assert TrafilaturaProvider()._get_section("https://formester.com/pricing") == "other"
