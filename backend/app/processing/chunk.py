# chunk.py – placeholder for document chunking utilities

"""Chunking utilities to split cleaned text into overlapping windows.
Default: 512 tokens per chunk with 50 token overlap.
"""

def chunk_text(cleaned_text: str, max_tokens: int = 200, overlap: int = 30) -> list[str]:
    """Split cleaned text into chunks of roughly max_tokens words with overlapping windows.
    """
    words = cleaned_text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        # Slice the words list
        chunk_words = words[i:i + max_tokens]
        chunks.append(" ".join(chunk_words))
        # Advance by size - overlap
        i += (max_tokens - overlap)
        if i >= len(words) or len(chunk_words) < max_tokens:
            break
    return chunks

