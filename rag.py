"""RAG: split a document into passages, embed them, and find the closest ones."""
import io

import numpy as np
from google.genai import types

EMBED_MODEL = "gemini-embedding-001"  # free tier; works across English and Hindi
DIMENSIONS = 768
CHUNK_CHARS = 600
OVERLAP = 100
MAX_CHARS = 40_000  # keeps one upload within the free limits
BATCH = 100  # most texts the API takes in one request


def read_document(name: str, data: bytes) -> str:
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        pages = PdfReader(io.BytesIO(data)).pages
        text = "\n".join(page.extract_text() or "" for page in pages)
    elif name.lower().endswith((".txt", ".md")):
        text = data.decode("utf-8-sig", errors="replace")
    else:
        raise ValueError("Use a .pdf, .txt or .md file.")
    if not text.strip():
        raise ValueError("No text found. A scanned PDF is only pictures.")
    if len(text) > MAX_CHARS:
        raise ValueError(f"Too long: {len(text)} characters, the limit is {MAX_CHARS}.")
    return text


def chunk(text: str) -> list:
    """Passages of about CHUNK_CHARS, cut between words, each overlapping the last."""
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_CHARS
        if end < len(text):
            space = text.rfind(" ", start + CHUNK_CHARS // 2, end)
            end = space if space != -1 else end
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        space = text.find(" ", end - OVERLAP, end)
        start = space + 1 if space != -1 else end
    return chunks


def embed(client, texts: list, task: str) -> list:
    """One unit-length vector per text. task tells the model how it will be used."""
    vectors = []
    for at in range(0, len(texts), BATCH):
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=texts[at:at + BATCH],
            config=types.EmbedContentConfig(task_type=task,
                                            output_dimensionality=DIMENSIONS))
        for item in result.embeddings:
            vector = np.array(item.values, dtype=np.float32)
            vectors.append(vector / (np.linalg.norm(vector) or 1))
    return vectors


def search(query: np.ndarray, rows: list, top: int = 3) -> list:
    """Cosine similarity: for unit vectors it is just the dot product."""
    scored = [{**row, "score": float(np.dot(query, np.frombuffer(row["vector"], np.float32)))}
              for row in rows]
    return sorted(scored, key=lambda row: row["score"], reverse=True)[:top]