import re
from providers.protocols import Chunk, Document

_MIN_CHUNK_LENGTH = 50


class SemanticChunker:
    def chunk(self, doc: Document) -> list[Chunk]:
        # Split on markdown headings or double newlines
        raw_sections = re.split(r'\n#{1,6} |\n\n', doc.content)
        chunks: list[Chunk] = []
        index = 0
        for section in raw_sections:
            text = section.strip()
            if len(text) < _MIN_CHUNK_LENGTH:
                continue
            chunks.append(Chunk(
                text=text,
                source_url=doc.url,
                section=doc.section,
                chunk_index=index,
            ))
            index += 1
        return chunks
