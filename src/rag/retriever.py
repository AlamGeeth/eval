"""Multi-strategy retriever: dense (ChromaDB), BM25, and hybrid (RRF)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from src.rag.index import DocumentIndex, tokenize

RetrievalStrategy = Literal["dense", "bm25", "hybrid"]

# Default minimum relevance thresholds below which docs mode abstains
DEFAULT_THRESHOLDS: dict[str, float] = {
    "dense": 0.48,   # cosine similarity in [0, 1]
    "bm25": 1.25,    # raw BM25 score
    "hybrid": 0.48,  # gated on underlying best dense similarity
}


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_name: str
    text: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None


@dataclass(frozen=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]
    strategy: RetrievalStrategy
    retrieval_ms: float
    best_score: float
    abstained_low_score: bool


class Retriever:
    def __init__(self, index: DocumentIndex, rrf_k: int = 60) -> None:
        self.index = index
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        strategy: RetrievalStrategy = "hybrid",
        top_k: int = 3,
        min_score: float | None = None,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        if not self.index.chunks:
            return RetrievalResult(
                chunks=[],
                strategy=strategy,
                retrieval_ms=0.0,
                best_score=0.0,
                abstained_low_score=True,
            )

        threshold = (
            DEFAULT_THRESHOLDS[strategy] if min_score is None else float(min_score)
        )

        if strategy == "dense":
            chunks = self._dense_search(query, top_k=top_k)
            best_score = chunks[0].score if chunks else 0.0
            abstained = best_score < threshold
        elif strategy == "bm25":
            chunks = self._bm25_search(query, top_k=top_k)
            best_score = chunks[0].score if chunks else 0.0
            abstained = best_score < threshold
        elif strategy == "hybrid":
            chunks, best_dense = self._hybrid_search(query, top_k=top_k)
            best_score = best_dense
            abstained = best_dense < threshold
        else:
            raise ValueError(f"Unknown retrieval strategy: {strategy}")

        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        return RetrievalResult(
            chunks=chunks,
            strategy=strategy,
            retrieval_ms=round(retrieval_ms, 2),
            best_score=round(best_score, 4),
            abstained_low_score=abstained,
        )

    def _dense_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        q_emb = self.index.embedder.embed_texts([query])[0]
        n = min(top_k, len(self.index.chunks))
        res = self.index.collection.query(
            query_embeddings=[q_emb],
            n_results=n,
            include=["documents", "metadatas", "distances"],
        )
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        out: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            sim = max(0.0, min(1.0, 1.0 - float(dist)))
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_name=meta.get("doc_name", ""),
                    text=doc,
                    score=round(sim, 4),
                    dense_score=round(sim, 4),
                )
            )
        return out

    def _bm25_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        assert self.index.bm25 is not None
        q_tokens = tokenize(query)
        scores = self.index.bm25.get_scores(q_tokens)
        ranked = sorted(
            enumerate(scores), key=lambda pair: pair[1], reverse=True
        )[:top_k]
        out: list[RetrievedChunk] = []
        for idx, sc in ranked:
            c = self.index.chunks[idx]
            out.append(
                RetrievedChunk(
                    chunk_id=c.chunk_id,
                    doc_name=c.doc_name,
                    text=c.text,
                    score=round(float(sc), 4),
                    bm25_score=round(float(sc), 4),
                )
            )
        return out

    def _hybrid_search(
        self, query: str, top_k: int
    ) -> tuple[list[RetrievedChunk], float]:
        pool_k = min(max(top_k * 2, 6), len(self.index.chunks))
        dense_hits = self._dense_search(query, top_k=pool_k)
        bm25_hits = self._bm25_search(query, top_k=pool_k)

        best_dense = dense_hits[0].dense_score or 0.0 if dense_hits else 0.0

        rrf_scores: dict[str, float] = {}
        dense_map: dict[str, float] = {}
        bm25_map: dict[str, float] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (
                self.rrf_k + rank
            )
            dense_map[hit.chunk_id] = hit.score

        for rank, hit in enumerate(bm25_hits, start=1):
            if hit.score <= 0:
                continue
            rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + 1.0 / (
                self.rrf_k + rank
            )
            bm25_map[hit.chunk_id] = hit.score

        ranked_ids = sorted(
            rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True
        )[:top_k]

        out: list[RetrievedChunk] = []
        for cid in ranked_ids:
            c = self.index.chunk_map[cid]
            out.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_name=c.doc_name,
                    text=c.text,
                    score=round(rrf_scores[cid], 5),
                    dense_score=dense_map.get(cid),
                    bm25_score=bm25_map.get(cid),
                )
            )
        return out, best_dense
