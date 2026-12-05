"""Truy xuất bằng chứng hybrid (BM25 + embedding) trên các nguồn còn hiệu lực."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from medgraph.models.aliases import normalize_alias
from medgraph.models.rag import DocumentChunk, RetrievedChunk
from medgraph.rag.store import ChunkRepository
from medgraph.rag.validity import is_chunk_valid


class TextEncoder(Protocol):
    """Giao diện encoder văn bản sang vector embedding (inject để dễ test)."""

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Mã hóa danh sách văn bản thành danh sách vector."""
        ...


class RetrievalStrategy(Protocol):
    """Strategy xếp hạng các chunk hợp lệ theo truy vấn."""

    def rank(
        self, query: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        """Trả về danh sách (chunk, score) sắp xếp giảm dần theo độ liên quan."""
        ...


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", normalize_alias(text))


def _cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(x * x for x in vec_b))
    denom = norm_a * norm_b
    if denom == 0.0:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b, strict=True)) / denom


class BM25ChunkStrategy:
    """Nhánh truy xuất từ vựng BM25 trên văn bản gốc đã chuẩn hóa không dấu."""

    def __init__(self, *, min_score: float = 0.0, k1: float = 1.2, b: float = 0.75) -> None:
        if min_score < 0:
            raise ValueError("min_score phải >= 0")
        self.min_score = min_score
        self.k1 = k1
        self.b = b

    def rank(
        self, query: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        query_tokens = _tokenize(query)
        if not query_tokens or not chunks:
            return []

        doc_tokens = [_tokenize(f"{chunk.section} {chunk.text}") for chunk in chunks]
        total_docs = len(doc_tokens)
        avg_len = sum(len(tokens) for tokens in doc_tokens) / total_docs
        if avg_len == 0.0:
            return []

        df = Counter(token for tokens in doc_tokens for token in set(tokens))
        scored: list[tuple[DocumentChunk, float]] = []

        for chunk, tokens in zip(chunks, doc_tokens, strict=True):
            if not tokens:
                continue
            tf = Counter(tokens)
            length_factor = 1.0 - self.b + self.b * (len(tokens) / avg_len)
            score = 0.0
            for token in query_tokens:
                freq = tf.get(token, 0)
                if freq == 0:
                    continue
                doc_freq = df[token]
                idf = math.log(1.0 + (total_docs - doc_freq + 0.5) / (doc_freq + 0.5))
                score += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * length_factor)

            if score > self.min_score:
                scored.append((chunk, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored


class EmbeddingChunkStrategy:
    """Nhánh truy xuất ngữ nghĩa bằng vector embedding và cosine similarity."""

    def __init__(self, encoder: TextEncoder, *, min_similarity: float = 0.0) -> None:
        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError("min_similarity phải nằm trong [-1, 1]")
        self.encoder = encoder
        self.min_similarity = min_similarity

    def rank(
        self, query: str, chunks: Sequence[DocumentChunk]
    ) -> list[tuple[DocumentChunk, float]]:
        if not query.strip() or not chunks:
            return []

        texts = [query, *(f"{chunk.section}: {chunk.text}" for chunk in chunks)]
        vectors = self.encoder.encode(texts)
        if len(vectors) != len(texts):
            raise ValueError("Số vector encoder trả về không khớp số văn bản đầu vào")

        query_vec = vectors[0]
        scored: list[tuple[DocumentChunk, float]] = []
        for chunk, vec in zip(chunks, vectors[1:], strict=True):
            sim = _cosine_similarity(query_vec, vec)
            if sim > self.min_similarity:
                scored.append((chunk, sim))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored


@dataclass
class _MergedCandidate:
    chunk: DocumentChunk
    rrf: float = 0.0
    bm25_score: float | None = None
    embedding_score: float | None = None
    bm25_rank: int | None = None
    embedding_rank: int | None = None


class HybridEvidenceRetriever:
    """Kết hợp BM25 và embedding bằng RRF sau khi lọc nguồn còn hiệu lực."""

    def __init__(
        self,
        store: ChunkRepository,
        encoder: TextEncoder,
        *,
        rrf_k: int = 60,
        bm25_min_score: float = 0.0,
        embedding_min_similarity: float = 0.0,
        bm25_weight: float = 1.0,
        embedding_weight: float = 1.0,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k phải > 0")
        if bm25_weight < 0 or embedding_weight < 0:
            raise ValueError("Trọng số nhánh không được âm")
        self.store = store
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.embedding_weight = embedding_weight
        self.bm25_strategy = BM25ChunkStrategy(min_score=bm25_min_score)
        self.embedding_strategy = EmbeddingChunkStrategy(
            encoder=encoder, min_similarity=embedding_min_similarity
        )

    def eligible_chunks(
        self,
        *,
        as_of: date | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[DocumentChunk]:
        """Lấy toàn bộ chunk hợp lệ tại ngày ``as_of`` trước khi xếp hạng."""
        allowed_sources = set(source_ids) if source_ids is not None else None
        chunks = self.store.list_chunks()
        return [
            chunk
            for chunk in chunks
            if (allowed_sources is None or chunk.source_id in allowed_sources)
            and is_chunk_valid(chunk, as_of=as_of)
        ]

    def retrieve_bm25(
        self,
        query: str,
        *,
        as_of: date | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Chạy riêng nhánh BM25 trên các chunk hợp lệ (phục vụ đối chiếu/ablation)."""
        if not query.strip():
            return []
        eligible = self.eligible_chunks(as_of=as_of, source_ids=source_ids)
        return self.bm25_strategy.rank(query, eligible)

    def retrieve_embedding(
        self,
        query: str,
        *,
        as_of: date | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Chạy riêng nhánh embedding trên các chunk hợp lệ (phục vụ đối chiếu/ablation)."""
        if not query.strip():
            return []
        eligible = self.eligible_chunks(as_of=as_of, source_ids=source_ids)
        return self.embedding_strategy.rank(query, eligible)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        as_of: date | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Truy xuất top-k bằng chứng hợp lệ bằng hybrid RRF giữa BM25 và embedding."""
        if top_k <= 0:
            raise ValueError("top_k phải > 0")
        if not query.strip():
            return []

        eligible = self.eligible_chunks(as_of=as_of, source_ids=source_ids)
        if not eligible:
            return []

        bm25_ranked = self.bm25_strategy.rank(query, eligible)
        emb_ranked = self.embedding_strategy.rank(query, eligible)

        merged: dict[str, _MergedCandidate] = {}

        for rank_idx, (chunk, score) in enumerate(bm25_ranked, start=1):
            entry = merged.setdefault(chunk.chunk_id, _MergedCandidate(chunk=chunk))
            entry.rrf += self.bm25_weight / (self.rrf_k + rank_idx)
            entry.bm25_score = score
            entry.bm25_rank = rank_idx

        for rank_idx, (chunk, score) in enumerate(emb_ranked, start=1):
            entry = merged.setdefault(chunk.chunk_id, _MergedCandidate(chunk=chunk))
            entry.rrf += self.embedding_weight / (self.rrf_k + rank_idx)
            entry.embedding_score = score
            entry.embedding_rank = rank_idx

        results = [
            RetrievedChunk(
                chunk=data.chunk,
                score=data.rrf,
                bm25_score=data.bm25_score,
                embedding_score=data.embedding_score,
                bm25_rank=data.bm25_rank,
                embedding_rank=data.embedding_rank,
            )
            for data in merged.values()
        ]
        results.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return results[:top_k]
