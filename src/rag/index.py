"""Vector (ChromaDB) and lexical (BM25) index builder."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Protocol

import chromadb
from google import genai
from rank_bm25 import BM25Okapi

from src.rag.chunker import Chunk, load_and_chunk_docs

TOKEN_RE = re.compile(r"[A-Za-z0-9_.-]+")


def tokenize(text: str) -> list[str]:
    """Simple lowercase alphanumeric tokenizer for BM25."""
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]


class Embedder(Protocol):
    def embed_texts(self, texts: list[str]) -> list[list[float]]: ...


class GeminiEmbedder:
    """Embedding wrapper around google-genai."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001") -> None:
        if not api_key:
            raise ValueError("Gemini API key is missing. Set `Gemini` in .env.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        # Batch requests cleanly
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.client.models.embed_content(model=self.model, contents=batch)
            for emb in resp.embeddings:
                vectors.append(list(emb.values))
        return vectors


class HashEmbedder:
    """Deterministic local embedder for offline unit tests only."""

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            for tok in tokenize(text):
                h = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if (h >> 8) % 2 == 0 else -1.0
                vec[idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class DocumentIndex:
    """Holds both a ChromaDB cosine collection and a BM25Okapi index over identical chunks."""

    def __init__(
        self,
        chunks: list[Chunk],
        chroma_dir: Path,
        collection_name: str,
        embedder: Embedder,
        rebuild: bool = False,
    ) -> None:
        self.chunks = chunks
        self.chunk_map: dict[str, Chunk] = {c.chunk_id: c for c in chunks}
        self.embedder = embedder

        # Build BM25 index in memory
        self._tokenized_corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

        # Build/load persistent ChromaDB index
        chroma_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=str(chroma_dir))
        if rebuild:
            try:
                self.chroma_client.delete_collection(collection_name)
            except Exception:
                pass
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Upsert if empty, count mismatch, or rebuild requested
        if chunks and (rebuild or self.collection.count() != len(chunks)):
            self._populate_chroma(chunks)

    def _populate_chroma(self, chunks: list[Chunk]) -> None:
        ids = [c.chunk_id for c in chunks]
        docs = [c.text for c in chunks]
        metadatas = [{"doc_name": c.doc_name, "chunk_id": c.chunk_id} for c in chunks]
        embeddings = self.embedder.embed_texts(docs)
        self.collection.upsert(
            ids=ids,
            documents=docs,
            metadatas=metadatas,
            embeddings=embeddings,
        )

    @classmethod
    def from_docs_dir(
        cls,
        docs_dir: Path,
        chroma_dir: Path,
        collection_name: str,
        embedder: Embedder,
        chunk_size: int = 420,
        chunk_overlap: int = 60,
        rebuild: bool = False,
    ) -> "DocumentIndex":
        chunks = load_and_chunk_docs(
            docs_dir=docs_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        return cls(
            chunks=chunks,
            chroma_dir=chroma_dir,
            collection_name=collection_name,
            embedder=embedder,
            rebuild=rebuild,
        )
