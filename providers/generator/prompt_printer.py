from providers.protocols import Chunk

_SYSTEM_PROMPT = (
    "You are a helpful assistant for Formester, a powerful form building platform. "
    "Answer the user's question using only the provided context. "
    "If the context does not contain enough information, say so clearly."
)


class PromptPrinterGenerator:
    def generate(self, query: str, chunks: list[Chunk]) -> str:
        context = "\n\n---\n\n".join(c.text for c in chunks)
        prompt = (
            f"=== SYSTEM PROMPT ===\n{_SYSTEM_PROMPT}\n\n"
            f"=== CONTEXT (retrieved chunks) ===\n{context}\n\n"
            f"=== USER QUERY ===\n{query}"
        )
        print(prompt)
        return prompt
