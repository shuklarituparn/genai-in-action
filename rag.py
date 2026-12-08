# Minimal retrieval: load -> chunk -> embed -> search -> answer with citations.
from pathlib import Path

import numpy as np

from llm import chat, embed


def load_text(path):
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def chunk(text, max_chars=700):
    # pack whole paragraphs together until a chunk reaches max_chars
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if current and len(current) + len(para) > max_chars:
            chunks.append(current)
            current = ""
        current = (current + "\n\n" + para).strip()
    if current:
        chunks.append(current)
    return chunks


class Index:
    def __init__(self, path):
        self.chunks = chunk(load_text(path))
        vectors = np.array(embed(self.chunks), dtype=float)
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def search(self, query, k=3):
        q = np.array(embed([query])[0], dtype=float)
        q = q / np.linalg.norm(q)
        scores = self.vectors @ q  # vectors are normalised, so this is cosine similarity
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i]), self.chunks[i]) for i in top]


def format_sources(hits):
    return "\n\n".join(f"[{i}] {text}" for i, _, text in hits)


ANSWER_PROMPT = (
    "Answer the question using ONLY the sources below. "
    "After every claim, cite the source number in square brackets, like [2]. "
    "If the sources do not contain the answer, say: "
    '"The document does not say." Do not use outside knowledge.'
)


def answer(index, question, k=3):
    hits = index.search(question, k)
    text = chat([
        {"role": "system", "content": ANSWER_PROMPT},
        {"role": "user", "content": f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}"},
    ], temperature=0)
    return text, hits
