import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBED_MODEL

def retrieve(query: str, index, metadata, top_k: int = 4):
    model = SentenceTransformer(EMBED_MODEL)
    q = model.encode([query]).astype('float32')
    q /= np.linalg.norm(q, axis=1, keepdims=True) + 1e-12

    D, I = index.search(q, top_k)

    results = []
    for score, idx in zip(D[0], I[0]):
        m = metadata[idx].copy()
        m["score"] = float(score)
        results.append(m)
    return results
