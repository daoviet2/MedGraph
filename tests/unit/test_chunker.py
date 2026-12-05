"""Unit test cho bộ chia mục RAG, kho chunk và script ingest_docs.py (F-027)."""

import sys
from datetime import date
from pathlib import Path

import pytest

from medgraph.graph.seed_reader import read_seed
from medgraph.models.rag import DocumentChunk, RawSourceDocument
from medgraph.rag.chunker import (
    MissingSectionError,
    MissingSourceError,
    SectionChunker,
    compute_chunk_id,
)
from medgraph.rag.store import ChunkIntegrityError, InMemoryChunkStore, JsonlChunkStore
from medgraph.rag.validity import is_chunk_valid

# Đảm bảo import được scripts/ingest_docs.py khi chạy pytest
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.ingest_docs import ingest_paths  # noqa: E402
from scripts.ingest_docs import main as ingest_main  # noqa: E402

_FIXTURES_DIR = _REPO_ROOT / "tests" / "fixtures" / "rag_docs"
_SEED_DIR = _REPO_ROOT / "data" / "seed"


@pytest.fixture
def sources_map():
    bundle = read_seed(_SEED_DIR, only=["sources"])
    return {src.id: src for src in bundle.sources}


@pytest.mark.unit
def test_chunk_document_preserves_sections_original_text_and_metadata(sources_map) -> None:
    chunker = SectionChunker(max_chars=500)
    raw = RawSourceDocument(
        source_id="SRC:BYT_COPD_2018",
        doc_version="2018.1",
        content=(
            "# Hướng dẫn COPD\n\n"
            "## Chẩn đoán xác định\n\n"
            "Ho mạn tính và khó thở tăng dần.\n\n"
            "## Điều trị ban đầu\n\n"
            "Cai thuốc lá là biện pháp quan trọng nhất."
        ),
    )

    chunks = chunker.chunk_document(raw, sources_map)

    assert len(chunks) == 2
    assert chunks[0].section == "Chẩn đoán xác định"
    assert chunks[0].section_path == ("Hướng dẫn COPD", "Chẩn đoán xác định")
    assert chunks[0].text == "Ho mạn tính và khó thở tăng dần."
    assert chunks[1].section == "Điều trị ban đầu"
    assert chunks[1].text == "Cai thuốc lá là biện pháp quan trọng nhất."

    # Kiểm tra metadata ánh xạ đầy đủ từ sources.csv
    for chunk in chunks:
        assert chunk.source_id == "SRC:BYT_COPD_2018"
        assert chunk.year == 2018
        assert chunk.effective_from == date(2018, 6, 25)
        assert chunk.effective_to == date(2023, 7, 3)
        assert chunk.status == "superseded"
        assert chunk.superseded_by == "SRC:BYT_COPD_2023"
        assert chunk.doc_version == "2018.1"
        assert not is_chunk_valid(chunk, as_of=date(2024, 1, 1))


@pytest.mark.unit
def test_chunk_id_is_deterministic_and_changes_when_content_changes(sources_map) -> None:
    chunker = SectionChunker(max_chars=800)
    doc_v1 = RawSourceDocument(
        source_id="SRC:BYT_COPD_2023",
        content="## Tiêu chuẩn\n\nĐo hô hấp ký sau test giãn phế quản.",
    )
    doc_v1_repeat = RawSourceDocument(
        source_id="SRC:BYT_COPD_2023",
        content="## Tiêu chuẩn\n\nĐo hô hấp ký sau test giãn phế quản.",
    )
    doc_v2 = RawSourceDocument(
        source_id="SRC:BYT_COPD_2023",
        content="## Tiêu chuẩn\n\nĐo hô hấp ký sau test giãn phế quản (cập nhật ngưỡng).",
    )

    c1 = chunker.chunk_document(doc_v1, sources_map)[0]
    c1_repeat = chunker.chunk_document(doc_v1_repeat, sources_map)[0]
    c2 = chunker.chunk_document(doc_v2, sources_map)[0]

    assert c1.chunk_id == c1_repeat.chunk_id
    assert c1.chunk_id != c2.chunk_id
    assert is_chunk_valid(c1, as_of=date(2024, 1, 1))


@pytest.mark.unit
def test_long_section_splits_within_same_section_only(sources_map) -> None:
    chunker = SectionChunker(max_chars=60)
    raw = RawSourceDocument(
        source_id="SRC:BYT_PNEUMONIA_2020",
        content=(
            "## Lâm sàng\n\n"
            "Sốt cao đột ngột kèm rét run. Ho khạc đờm mủ hoặc đờm màu gỉ sắt. "
            "Đau ngực kiểu màng phổi tăng khi hít sâu."
        ),
    )

    chunks = chunker.chunk_document(raw, sources_map)

    assert len(chunks) >= 2
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.section == "Lâm sàng" for c in chunks)
    assert all(len(c.text) <= 60 for c in chunks)


@pytest.mark.unit
def test_missing_source_or_section_raises_error(sources_map) -> None:
    chunker = SectionChunker()

    with pytest.raises(MissingSourceError):
        chunker.chunk_document(
            RawSourceDocument(
                source_id="SRC:KHONG_TON_TAI",
                content="## Mục 1\n\nNội dung.",
            ),
            sources_map,
        )

    with pytest.raises(MissingSectionError):
        chunker.chunk_document(
            RawSourceDocument(
                source_id="SRC:BYT_COPD_2023",
                content="Đoạn văn không nằm trong bất kỳ mục nào.",
            ),
            sources_map,
        )

    with pytest.raises(MissingSectionError):
        chunker.chunk_document(
            RawSourceDocument(
                source_id="SRC:BYT_COPD_2023",
                content="Nội dung mồ côi trước heading.\n\n## Mục hợp lệ\n\nCó nội dung.",
            ),
            sources_map,
        )


@pytest.mark.unit
def test_store_rejects_repointing_existing_chunk_id_to_different_text() -> None:
    store = InMemoryChunkStore()
    chunk_a = DocumentChunk(
        chunk_id=compute_chunk_id("SRC:BYT_COPD_2023", "Mục A", "Văn bản gốc A"),
        text="Văn bản gốc A",
        source_id="SRC:BYT_COPD_2023",
        year=2023,
        section="Mục A",
        section_path=("Mục A",),
        chunk_index=0,
        effective_from=date(2023, 7, 4),
        status="active",
        content_hash="a" * 64,
    )
    chunk_tampered = chunk_a.model_copy(update={"text": "Văn bản khác B", "content_hash": "b" * 64})

    store.upsert([chunk_a])
    with pytest.raises(ChunkIntegrityError):
        store.upsert([chunk_tampered])


@pytest.mark.unit
def test_ingest_docs_fixture_idempotent_and_traceable(tmp_path: Path) -> None:
    index_path = tmp_path / "chunks.jsonl"

    # Lần 1: nạp fixture có 2 phiên bản nguồn (2018 superseded, 2023 active), mỗi nguồn 2 mục
    chunks_run1, stats_run1 = ingest_paths(
        input_path=_FIXTURES_DIR,
        seed_dir=_SEED_DIR,
        index_path=index_path,
    )
    assert stats_run1 is not None
    assert stats_run1.total_chunks == 4
    assert stats_run1.inserted == 4
    assert stats_run1.unchanged == 0

    # Lần 2: nạp lại cùng phiên bản tài liệu -> không nhân đôi chunk
    chunks_run2, stats_run2 = ingest_paths(
        input_path=_FIXTURES_DIR,
        seed_dir=_SEED_DIR,
        index_path=index_path,
    )
    assert stats_run2 is not None
    assert stats_run2.inserted == 0
    assert stats_run2.unchanged == 4
    assert len(chunks_run2) == 4

    # Tra ngược bằng chunk_id và đối chiếu văn bản gốc với file đầu vào
    store = JsonlChunkStore(index_path)
    assert store.count() == 4
    copd_2023_raw = (_FIXTURES_DIR / "byt_copd_2023.md").read_text(encoding="utf-8")
    copd_2018_raw = (_FIXTURES_DIR / "byt_copd_2018.md").read_text(encoding="utf-8")

    for chunk in chunks_run1:
        fetched = store.get_by_id(chunk.chunk_id)
        assert fetched is not None
        assert fetched == chunk
        if chunk.source_id == "SRC:BYT_COPD_2023":
            assert chunk.text in copd_2023_raw
            assert chunk.status == "active"
            assert chunk.superseded_by is None
        else:
            assert chunk.text in copd_2018_raw
            assert chunk.status == "superseded"
            assert chunk.superseded_by == "SRC:BYT_COPD_2023"


@pytest.mark.unit
def test_ingest_docs_when_content_changes_old_id_stays_bound_to_old_text(tmp_path: Path) -> None:
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    doc_file = docs_dir / "guide.md"
    index_path = tmp_path / "chunks.jsonl"

    doc_file.write_text(
        "---\nsource_id: SRC:BYT_COPD_2023\n---\n## Mục 1\n\nNội dung bản một.\n",
        encoding="utf-8",
    )
    chunks_v1, _ = ingest_paths(input_path=docs_dir, seed_dir=_SEED_DIR, index_path=index_path)
    old_id = chunks_v1[0].chunk_id

    # Sửa nội dung tài liệu
    doc_file.write_text(
        "---\nsource_id: SRC:BYT_COPD_2023\n---\n## Mục 1\n\nNội dung bản hai đã sửa.\n",
        encoding="utf-8",
    )
    chunks_v2, stats_v2 = ingest_paths(
        input_path=docs_dir, seed_dir=_SEED_DIR, index_path=index_path
    )
    new_id = chunks_v2[0].chunk_id

    assert stats_v2 is not None and stats_v2.inserted == 1
    assert new_id != old_id
    store = JsonlChunkStore(index_path)
    old_chunk = store.get_by_id(old_id)
    new_chunk = store.get_by_id(new_id)
    assert old_chunk is not None and old_chunk.text == "Nội dung bản một."
    assert new_chunk is not None and new_chunk.text == "Nội dung bản hai đã sửa."


@pytest.mark.unit
def test_ingest_cli_returns_nonzero_when_missing_source_or_section(tmp_path: Path) -> None:
    bad_source = tmp_path / "no_source.md"
    bad_source.write_text("## Mục 1\n\nNội dung.\n", encoding="utf-8")

    exit_code_1 = ingest_main(
        [
            "--input",
            str(bad_source),
            "--seed-dir",
            str(_SEED_DIR),
            "--index-path",
            str(tmp_path / "idx.jsonl"),
        ]
    )
    assert exit_code_1 == 1

    bad_section = tmp_path / "no_section.md"
    bad_section.write_text(
        "---\nsource_id: SRC:BYT_COPD_2023\n---\nVăn bản không có heading.\n",
        encoding="utf-8",
    )
    exit_code_2 = ingest_main(
        [
            "--input",
            str(bad_section),
            "--seed-dir",
            str(_SEED_DIR),
            "--index-path",
            str(tmp_path / "idx.jsonl"),
        ]
    )
    assert exit_code_2 == 1
