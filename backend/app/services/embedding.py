from sentence_transformers import SentenceTransformer
import numpy as np
import os

# Force offline mode to prevent hanging on network calls during model init
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

_MODEL = None

def _get_model() -> SentenceTransformer:
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(
            'sentence-transformers/all-MiniLM-L6-v2',
            local_files_only=True,
        )
    return _MODEL

def get_embedding(text: str) -> np.ndarray:
    """Return a normalized embedding vector for the given text."""
    emb = _get_model().encode(text, convert_to_numpy=True)
    norm = np.linalg.norm(emb) + 1e-10
    return emb / norm
