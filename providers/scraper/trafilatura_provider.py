import trafilatura
from providers.protocols import Document

_SECTION_PREFIXES = {
    "/blog": "blog",
    "/features": "features",
    "/use-case": "use-case",
    "/integrations": "integrations",
}


class TrafilaturaProvider:
    def scrape(self, urls: list[str]) -> list[Document]:
        documents: list[Document] = []
        for url in urls:
            downloaded = trafilatura.fetch_url(url)
            if downloaded is None:
                continue
            content = trafilatura.extract(downloaded, output_format="markdown")
            if content is None:
                continue
            documents.append(Document(
                url=url,
                content=content,
                section=self._get_section(url),
            ))
        return documents

    def _get_section(self, url: str) -> str:
        path = url.replace("https://formester.com", "")
        for prefix, section in _SECTION_PREFIXES.items():
            if path.startswith(prefix):
                return section
        return "other"
