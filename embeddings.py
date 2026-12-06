"""Optional sentence embeddings for duplicate detection (falls back to TF-IDF when not installed)."""
import os
_model = None
def available():
    if os.environ.get("USE_EMBEDDINGS", "1") != "1": return False
    try: import sentence_transformers; return True
    except Exception: return False
def embed(texts):
    global _model
    from sentence_transformers import SentenceTransformer
    if _model is None: _model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    return _model.encode(list(texts), normalize_embeddings=True)
