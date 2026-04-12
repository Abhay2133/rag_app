from providers.protocols import Chunk, Document


class FixedChunker:
    def __init__(self, chunk_size: int = 512, overlap: int = 50):
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, doc: Document) -> list[Chunk]:
        words = doc.content.split()
        chunks: list[Chunk] = []
        start = 0
        index = 0
        while start < len(words):
            end = min(start + self.chunk_size, len(words))
            text = " ".join(words[start:end])
            chunks.append(Chunk(
                text=text,
                source_url=doc.url,
                section=doc.section,
                chunk_index=index,
            ))
            start += self.chunk_size - self.overlap
            index += 1
        return chunks
