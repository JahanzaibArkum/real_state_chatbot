import os
import subprocess

import re
from config import PDF_FOLDER

EXTRACTOR = "./extract_pdf"  # your C++ binary


def extract_pdf_text(pdf_path: str) -> str:
    if not os.path.exists(EXTRACTOR):
        raise FileNotFoundError(f"Missing extractor: {EXTRACTOR}")

    result = subprocess.run([EXTRACTOR, pdf_path], capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"PDF extraction failed for {pdf_path}: {result.stderr}")

    return result.stdout


def text_to_sentence_chunks(text: str, max_sentences: int = 4) -> list:
    # Simple sentence split using regex for '.', '!', '?'
    sentences = re.split(r'[.!?]\s+', text)
    chunks = []
    for i in range(0, len(sentences), max_sentences):
        chunk = " ".join(sentences[i:i + max_sentences]).strip()
        if chunk:
            chunks.append(chunk)
    return chunks


def yield_all_pdf_chunks():
    """Yield (chunk_text, source_name) for each PDF in pdfs/"""
    for pdf in sorted(os.listdir(PDF_FOLDER)):
        if not pdf.lower().endswith(".pdf"):
            continue
        full_path = os.path.join(PDF_FOLDER, pdf)
        raw = extract_pdf_text(full_path)
        chunks = text_to_sentence_chunks(raw)
        for c in chunks:
            yield c, pdf
