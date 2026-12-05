"""Giao diện lưu trữ và tra cứu chunk bằng chứng (Repository pattern)."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from medgraph.models.rag import DocumentChunk, IngestStats


class ChunkIntegrityError(ValueError):
    """Lỗi khi phát hiện chunk_id cũ bị trỏ sang nội dung khác."""


class ChunkRepository(Protocol):
    """Hợp đồng trừu tượng cho kho lưu trữ chunk (JSONL, in-memory, Qdrant...)."""

    def upsert(self, chunks: Sequence[DocumentChunk]) -> IngestStats:
        """Nạp danh sách chunk một cách idempotent theo chunk_id."""
        ...

    def get_by_id(self, chunk_id: str) -> DocumentChunk | None:
        """Tra ngược chunk gốc bằng chunk_id."""
        ...

    def list_chunks(self, *, source_id: str | None = None) -> list[DocumentChunk]:
        """Liệt kê toàn bộ chunk (có thể lọc theo source_id)."""
        ...

    def count(self) -> int:
        """Trả về tổng số chunk hiện có trong kho."""
        ...


class InMemoryChunkStore:
    """Kho lưu trữ chunk trong bộ nhớ dùng cho unit test và pipeline offline."""

    def __init__(self, initial_chunks: Sequence[DocumentChunk] = ()) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        if initial_chunks:
            self.upsert(initial_chunks)

    def upsert(self, chunks: Sequence[DocumentChunk]) -> IngestStats:
        inserted = 0
        unchanged = 0
        for chunk in chunks:
            existing = self._chunks.get(chunk.chunk_id)
            if existing is None:
                self._chunks[chunk.chunk_id] = chunk
                inserted += 1
            elif existing.content_hash == chunk.content_hash and existing.text == chunk.text:
                unchanged += 1
            else:
                raise ChunkIntegrityError(
                    f"Xung đột toàn vẹn tại chunk_id '{chunk.chunk_id}': "
                    "ID cũ không được phép trỏ sang nội dung khác"
                )
        return IngestStats(
            total_chunks=len(chunks),
            inserted=inserted,
            unchanged=unchanged,
        )

    def get_by_id(self, chunk_id: str) -> DocumentChunk | None:
        return self._chunks.get(chunk_id)

    def list_chunks(self, *, source_id: str | None = None) -> list[DocumentChunk]:
        values = list(self._chunks.values())
        if source_id is None:
            return values
        return [chunk for chunk in values if chunk.source_id == source_id]

    def count(self) -> int:
        return len(self._chunks)


class JsonlChunkStore:
    """Kho lưu trữ chunk dạng JSONL UTF-8 trên đĩa, hỗ trợ nạp lại idempotent."""

    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self._memory = InMemoryChunkStore()
        if self.index_path.exists():
            self._load()

    def _load(self) -> None:
        loaded: list[DocumentChunk] = []
        with self.index_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    loaded.append(DocumentChunk.model_validate_json(stripped))
        self._memory.upsert(loaded)

    def _flush(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.index_path.with_suffix(".jsonl.tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for chunk in self._memory.list_chunks():
                handle.write(chunk.model_dump_json())
                handle.write("\n")
        tmp_path.replace(self.index_path)

    def upsert(self, chunks: Sequence[DocumentChunk]) -> IngestStats:
        stats = self._memory.upsert(chunks)
        if stats.inserted > 0 or not self.index_path.exists():
            self._flush()
        return stats

    def get_by_id(self, chunk_id: str) -> DocumentChunk | None:
        return self._memory.get_by_id(chunk_id)

    def list_chunks(self, *, source_id: str | None = None) -> list[DocumentChunk]:
        return self._memory.list_chunks(source_id=source_id)

    def count(self) -> int:
        return self._memory.count()
