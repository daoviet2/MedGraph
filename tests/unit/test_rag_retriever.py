"""Unit test cho HybridEvidenceRetriever (F-028)."""

import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest

from medgraph.models.rag import DocumentChunk
from medgraph.rag.chunker import compute_chunk_id, compute_content_hash
from medgraph.rag.retriever import HybridEvidenceRetriever
from medgraph.rag.store import InMemoryChunkStore, JsonlChunkStore

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ingest_docs import ingest_paths  # noqa: E402

_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures" / "rag_docs"
_SEED_DIR = _REPO_ROOT / "data" / "seed"


class FakeEncoder:
    """Encoder giả lập theo quy tắc từ khóa để kiểm thử nhánh embedding không tải model."""

    def __init__(self, mapping: dict[str, list[float]] | None = None) -> None:
        self.mapping = mapping or {}
        self.calls: int = 0

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.calls += 1
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            matched_vec: list[float] | None = None
            for key, vec in self.mapping.items():
                if key.lower() in lower:
                    matched_vec = vec
                    break
            vectors.append(matched_vec if matched_vec is not None else [0.0, 0.0, 1.0])
        return vectors


def _make_chunk(
    *,
    source_id: str,
    section: str,
    text: str,
    year: int = 2023,
    effective_from: date = date(2023, 1, 1),
    effective_to: date | None = None,
    status: str = "active",
    superseded_by: str | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=compute_chunk_id(source_id, section, text),
        text=text,
        source_id=source_id,
        year=year,
        section=section,
        section_path=(section,),
        chunk_index=0,
        effective_from=effective_from,
        effective_to=effective_to,
        status=status,
        superseded_by=superseded_by,
        content_hash=compute_content_hash(text),
    )


@pytest.mark.unit
def test_hybrid_merges_single_branch_and_deduplicates_reproducibly() -> None:
    chunk_both = _make_chunk(
        source_id="SRC:BYT_COPD_2023",
        section="Chẩn đoán",
        text="Đo hô hấp ký FEV1/FVC dưới 0,70 để xác nhận tắc nghẽn.",
    )
    chunk_bm25_only = _make_chunk(
        source_id="SRC:BYT_COPD_2023",
        section="Triệu chứng",
        text="Bệnh nhân có khạc đờm mạn tính kéo dài nhiều tháng.",
    )
    chunk_emb_only = _make_chunk(
        source_id="SRC:BYT_COPD_2023",
        section="Cận lâm sàng",
        text="Kiểm tra chức năng thông khí phổi bằng phế dung kế.",
    )

    store = InMemoryChunkStore([chunk_both, chunk_bm25_only, chunk_emb_only])
    encoder = FakeEncoder(
        {
            # Truy vấn và 2 chunk (both + emb_only) cùng hướng [1, 0, 0]
            # chunk bm25_only trực giao [0, 1, 0]
            "hô hấp ký": [1.0, 0.0, 0.0],
            "thông khí phổi": [1.0, 0.0, 0.0],
            "khạc đờm": [0.0, 1.0, 0.0],
        }
    )
    retriever = HybridEvidenceRetriever(store=store, encoder=encoder)
    query = "hô hấp ký khạc đờm"
    query_date = date(2024, 6, 1)

    bm25_only_res = retriever.retrieve_bm25(query, as_of=query_date)
    emb_only_res = retriever.retrieve_embedding(query, as_of=query_date)
    hybrid_run1 = retriever.retrieve(query, top_k=5, as_of=query_date)
    hybrid_run2 = retriever.retrieve(query, top_k=5, as_of=query_date)

    assert {c.chunk_id for c, _ in bm25_only_res} == {chunk_both.chunk_id, chunk_bm25_only.chunk_id}
    assert {c.chunk_id for c, _ in emb_only_res} == {chunk_both.chunk_id, chunk_emb_only.chunk_id}

    # Hợp nhất giữ cả đoạn chỉ 1 nhánh tìm thấy, không trùng lặp và tái lập
    assert hybrid_run1 == hybrid_run2
    returned_ids = [item.chunk.chunk_id for item in hybrid_run1]
    assert len(returned_ids) == 3
    assert set(returned_ids) == {
        chunk_both.chunk_id,
        chunk_bm25_only.chunk_id,
        chunk_emb_only.chunk_id,
    }
    # Chunk xuất hiện ở cả hai nhánh đứng đầu tiên vì tổng RRF lớn nhất
    assert returned_ids[0] == chunk_both.chunk_id
    assert hybrid_run1[0].bm25_rank is not None
    assert hybrid_run1[0].embedding_rank is not None
    assert hybrid_run1[0].chunk.source_id == "SRC:BYT_COPD_2023"
    assert hybrid_run1[0].chunk.year == 2023


@pytest.mark.unit
def test_invalid_sources_never_occupy_topk_slots_despite_high_scores() -> None:
    # Các nguồn không hợp lệ khớp 100% truy vấn ở cả BM25 lẫn embedding
    superseded_chunk = _make_chunk(
        source_id="SRC:BYT_COPD_2018",
        section="Chẩn đoán",
        text="viêm phổi cộng đồng sốt cao rét run",
        year=2018,
        effective_from=date(2018, 6, 25),
        effective_to=date(2023, 7, 3),
        status="superseded",
        superseded_by="SRC:BYT_COPD_2023",
    )
    expired_chunk = _make_chunk(
        source_id="SRC:BYT_PNEUMONIA_2020",
        section="Chẩn đoán cũ",
        text="viêm phổi cộng đồng sốt cao rét run",
        year=2020,
        effective_from=date(2020, 1, 1),
        effective_to=date(2022, 12, 31),
        status="active",
    )
    future_chunk = _make_chunk(
        source_id="SRC:BYT_ASTHMA_2020",
        section="Chẩn đoán tương lai",
        text="viêm phổi cộng đồng sốt cao rét run",
        year=2026,
        effective_from=date(2026, 1, 1),
        status="active",
    )
    valid_chunk = _make_chunk(
        source_id="SRC:BYT_PNEUMONIA_2020",
        section="Chẩn đoán hiện hành",
        text="viêm phổi cộng đồng biểu hiện sốt",
        year=2020,
        effective_from=date(2020, 11, 19),
        status="active",
    )

    store = InMemoryChunkStore([superseded_chunk, expired_chunk, future_chunk, valid_chunk])
    encoder = FakeEncoder({"viêm phổi": [1.0, 0.0, 0.0]})
    retriever = HybridEvidenceRetriever(store=store, encoder=encoder)

    # top_k=1 vẫn phải trả về valid_chunk thay vì bị các nguồn không hợp lệ chiếm chỗ
    results = retriever.retrieve(
        "viêm phổi cộng đồng sốt cao rét run",
        top_k=1,
        as_of=date(2024, 6, 1),
    )

    assert len(results) == 1
    assert results[0].chunk.chunk_id == valid_chunk.chunk_id


@pytest.mark.unit
def test_returns_empty_when_no_valid_sources_without_calling_encoder() -> None:
    expired_only = _make_chunk(
        source_id="SRC:BYT_COPD_2018",
        section="Mục 1",
        text="khó thở ho kéo dài",
        year=2018,
        effective_from=date(2018, 6, 25),
        effective_to=date(2023, 7, 3),
        status="superseded",
        superseded_by="SRC:BYT_COPD_2023",
    )
    store = InMemoryChunkStore([expired_only])
    encoder = FakeEncoder({"khó thở": [1.0, 0.0, 0.0]})
    retriever = HybridEvidenceRetriever(store=store, encoder=encoder)

    results = retriever.retrieve("khó thở", top_k=5, as_of=date(2024, 1, 1))

    assert results == []
    assert encoder.calls == 0


@pytest.mark.unit
def test_retriever_works_on_f027_ingested_jsonl_index(tmp_path: Path) -> None:
    index_path = tmp_path / "chunks.jsonl"
    ingest_paths(input_path=_FIXTURES_DIR, seed_dir=_SEED_DIR, index_path=index_path)

    store = JsonlChunkStore(index_path)
    encoder = FakeEncoder(
        {
            "hô hấp ký": [1.0, 0.0, 0.0],
            "chức năng hô hấp": [1.0, 0.0, 0.0],
        }
    )
    retriever = HybridEvidenceRetriever(store=store, encoder=encoder)

    results = retriever.retrieve(
        "đo hô hấp ký giãn phế quản",
        top_k=5,
        as_of=date(2024, 6, 1),
    )

    assert results
    assert all(item.chunk.source_id == "SRC:BYT_COPD_2023" for item in results)
    assert all(item.chunk.status == "active" for item in results)
