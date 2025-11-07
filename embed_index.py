import os
import pickle
import glob
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from config import PDF_FOLDER, INDEX_PATH, META_PATH, EMBED_MODEL
from pdf_utils import extract_pdf_text, text_to_sentence_chunks


def build_index():
    model = SentenceTransformer(EMBED_MODEL)

    embeddings = []
    metadata = []

    pdf_files = glob.glob(os.path.join(PDF_FOLDER, "*.pdf"))

    for pdf in pdf_files:
        text = extract_pdf_text(pdf)
        chunks = text_to_sentence_chunks(text)
        for idx, chunk in enumerate(chunks):
            emb = model.encode(chunk)
            embeddings.append(emb)
            metadata.append({
                "text": chunk,
                "source": os.path.basename(pdf),
                "id": f"{os.path.basename(pdf)}_{idx}"
            })

    X = np.array(embeddings).astype('float32')
    faiss.normalize_L2(X)
    index = faiss.IndexFlatIP(X.shape[1])
    index.add(X)

    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "wb") as f:
        pickle.dump(metadata, f)

    return index, metadata


def load_or_build_index():
    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        index = faiss.read_index(INDEX_PATH)
        with open(META_PATH, 'rb') as f:
            metadata = pickle.load(f)
        return index, metadata

    return build_index()