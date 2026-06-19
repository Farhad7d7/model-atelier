from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import faiss
import numpy as np

from .config import KNOWLEDGE_BASES_DIR
from .datasets import chunk_text, _read_file
from .jobs import Job


DEFAULT_EMBEDDING_BACKEND = "tfidf-faiss"
TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


@dataclass
class KnowledgeChunk:
    id: int
    source: str
    text: str


def safe_name(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name).strip("_")
    return safe or datetime.now().strftime("knowledge_%Y%m%d_%H%M%S")


def knowledge_base_dir(name: str) -> Path:
    return KNOWLEDGE_BASES_DIR / safe_name(name)


def _normalize(vectors: np.ndarray) -> np.ndarray:
    faiss.normalize_L2(vectors)
    return vectors


def _read_chunks(path: Path) -> list[dict]:
    chunks_file = path / "chunks.jsonl"
    if not chunks_file.exists():
        return []
    with chunks_file.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def list_knowledge_bases() -> list[dict]:
    items = []
    for path in sorted(KNOWLEDGE_BASES_DIR.glob("*")):
        meta_path = path / "atelier_meta.json"
        if meta_path.exists():
            items.append(json.loads(meta_path.read_text(encoding="utf-8")))
    return items


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in TOKEN_PATTERN.findall(text)]


def _fit_tfidf(texts: list[str], max_features: int = 4096) -> tuple[dict[str, int], list[float], np.ndarray]:
    tokenized = [_tokens(text) for text in texts]
    document_frequency: dict[str, int] = {}
    for tokens in tokenized:
        for token in set(tokens):
            document_frequency[token] = document_frequency.get(token, 0) + 1

    vocabulary_terms = sorted(
        document_frequency,
        key=lambda token: (document_frequency[token], len(token), token),
        reverse=True,
    )[:max_features]
    vocabulary = {token: index for index, token in enumerate(vocabulary_terms)}
    idf = [
        math.log((1 + len(texts)) / (1 + document_frequency[token])) + 1
        for token in vocabulary_terms
    ]
    return vocabulary, idf, _tfidf_matrix(tokenized, vocabulary, idf)


def _tfidf_matrix(tokenized: list[list[str]], vocabulary: dict[str, int], idf: list[float]) -> np.ndarray:
    vectors = np.zeros((len(tokenized), len(vocabulary)), dtype="float32")
    for row, tokens in enumerate(tokenized):
        if not tokens:
            continue
        counts: dict[int, int] = {}
        for token in tokens:
            index = vocabulary.get(token)
            if index is not None:
                counts[index] = counts.get(index, 0) + 1
        if not counts:
            continue
        total = sum(counts.values())
        for index, count in counts.items():
            vectors[row, index] = (count / total) * idf[index]
    return vectors


def _transform_tfidf(texts: list[str], vocabulary: dict[str, int], idf: list[float]) -> np.ndarray:
    return _tfidf_matrix([_tokens(text) for text in texts], vocabulary, idf)


def build_knowledge_base(
    job: Job,
    name: str,
    uploaded_paths: Iterable[Path],
    embedding_backend: str = DEFAULT_EMBEDDING_BACKEND,
    chunk_chars: int = 1000,
) -> dict:
    kb_dir = knowledge_base_dir(name)
    kb_dir.mkdir(parents=True, exist_ok=True)

    job.message = "Extracting document text"
    chunks: list[KnowledgeChunk] = []
    for path in uploaded_paths:
        text = _read_file(path)
        for chunk in chunk_text(text, max_chars=chunk_chars):
            if chunk.strip():
                chunks.append(KnowledgeChunk(id=len(chunks), source=path.name, text=chunk.strip()))

    if not chunks:
        raise ValueError("No usable text was found in the uploaded documents.")

    chunks_file = kb_dir / "chunks.jsonl"
    with chunks_file.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.__dict__, ensure_ascii=False) + "\n")

    texts = [chunk.text for chunk in chunks]
    if embedding_backend == "tfidf-faiss":
        job.message = f"Vectorizing {len(chunks)} chunks with TF-IDF"
        vocabulary, idf, vectors = _fit_tfidf(texts)
        (kb_dir / "vectorizer.json").write_text(
            json.dumps({"vocabulary": vocabulary, "idf": idf}, ensure_ascii=False),
            encoding="utf-8",
        )
    else:
        job.message = f"Loading embedding model: {embedding_backend}"
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(embedding_backend)
        job.message = f"Embedding {len(chunks)} chunks"
        vectors = embedder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

    job.message = "Writing FAISS index"
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(_normalize(vectors))
    faiss.write_index(index, str(kb_dir / "index.faiss"))

    meta = {
        "name": kb_dir.name,
        "path": str(kb_dir),
        "chunks": len(chunks),
        "documents": sorted({chunk.source for chunk in chunks}),
        "embedding_backend": embedding_backend,
        "index": "FAISS IndexFlatIP over normalized local vectors",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    (kb_dir / "atelier_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def retrieve(name: str, query: str, top_k: int = 4) -> list[dict]:
    kb_dir = knowledge_base_dir(name)
    meta_path = kb_dir / "atelier_meta.json"
    index_path = kb_dir / "index.faiss"
    if not meta_path.exists() or not index_path.exists():
        raise FileNotFoundError(f"Knowledge base not found: {name}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    chunks = _read_chunks(kb_dir)
    if not chunks:
        raise FileNotFoundError(f"Knowledge base has no chunks: {name}")

    embedding_backend = meta.get("embedding_backend", DEFAULT_EMBEDDING_BACKEND)
    if embedding_backend == "tfidf-faiss":
        vectorizer = json.loads((kb_dir / "vectorizer.json").read_text(encoding="utf-8"))
        query_vector = _transform_tfidf([query], vectorizer["vocabulary"], vectorizer["idf"])
    else:
        from sentence_transformers import SentenceTransformer

        embedder = SentenceTransformer(embedding_backend)
        query_vector = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True).astype("float32")
    index = faiss.read_index(str(index_path))
    scores, ids = index.search(_normalize(query_vector), min(top_k, len(chunks)))

    results = []
    for score, chunk_id in zip(scores[0], ids[0], strict=False):
        if chunk_id < 0:
            continue
        chunk = chunks[int(chunk_id)]
        results.append(
            {
                "score": float(score),
                "source": chunk["source"],
                "text": chunk["text"],
            }
        )
    return results
