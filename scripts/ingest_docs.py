#!/usr/bin/env python3
"""Script nạp tài liệu y khoa theo mục vào kho chỉ mục chunk RAG.

Sử dụng:
    python scripts/ingest_docs.py --input tests/fixtures/rag_docs
    python scripts/ingest_docs.py --input docs_dir --index-path .cache/rag/chunks.jsonl --dry-run
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from medgraph.config import get_settings
from medgraph.graph.seed_reader import read_seed
from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.rag import DocumentChunk, IngestStats, RawSourceDocument
from medgraph.rag.chunker import (
    ChunkingError,
    MissingSourceError,
    SectionChunker,
    parse_markdown_front_matter,
)
from medgraph.rag.store import ChunkIntegrityError, JsonlChunkStore


def _collect_markdown_files(input_path: Path) -> list[Path]:
    if not input_path.exists():
        raise FileNotFoundError(f"Đường dẫn đầu vào không tồn tại: {input_path}")
    if input_path.is_file():
        return [input_path]
    files = sorted(p for p in input_path.rglob("*.md") if p.is_file())
    if not files:
        raise FileNotFoundError(f"Không tìm thấy tệp .md nào trong thư mục: {input_path}")
    return files


def _load_sources_map(seed_dir: Path) -> dict[str, SourceDocRecord]:
    sources_csv = seed_dir / "sources.csv"
    if not sources_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy sổ nguồn sources.csv tại: {sources_csv}")
    bundle = read_seed(seed_dir, only=["sources"])
    return {src.id: src for src in bundle.sources}


def ingest_paths(
    *,
    input_path: Path,
    seed_dir: Path,
    index_path: Path,
    max_chars: int = 800,
    dry_run: bool = False,
) -> tuple[list[DocumentChunk], IngestStats | None]:
    """Đọc, chia mục và nạp các tài liệu Markdown vào JsonlChunkStore."""
    sources = _load_sources_map(seed_dir)
    files = _collect_markdown_files(input_path)
    chunker = SectionChunker(max_chars=max_chars)

    all_chunks: list[DocumentChunk] = []
    for file_path in files:
        raw_text = file_path.read_text(encoding="utf-8")
        meta, body = parse_markdown_front_matter(raw_text)
        source_id = meta.get("source_id")
        if not source_id or not isinstance(source_id, str):
            raise MissingSourceError(
                f"Tệp '{file_path}' thiếu trường 'source_id' trong YAML front-matter"
            )
        doc_version = meta.get("doc_version")
        doc = RawSourceDocument(
            source_id=source_id,
            content=body,
            doc_version=str(doc_version) if doc_version is not None else None,
        )
        all_chunks.extend(chunker.chunk_document(doc, sources))

    if dry_run:
        return all_chunks, None

    store = JsonlChunkStore(index_path)
    stats = store.upsert(all_chunks)
    return all_chunks, stats


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm khởi chạy CLI nạp tài liệu bằng chứng."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Chia tài liệu y khoa theo mục và lập chỉ mục bằng chứng RAG."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Tệp .md hoặc thư mục chứa tài liệu .md có front-matter source_id.",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=None,
        help="Thư mục chứa sources.csv (mặc định lấy từ Settings.seed_dir).",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=None,
        help="Đường dẫn tệp chỉ mục JSONL (mặc định .cache/rag/chunks.jsonl).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=800,
        help="Số ký tự tối đa mỗi chunk trong cùng một mục (mặc định 800).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ kiểm tra và chia mục, không ghi tệp chỉ mục.",
    )

    args = parser.parse_args(argv)

    seed_dir = args.seed_dir
    index_path = args.index_path
    if seed_dir is None or index_path is None:
        settings = get_settings()
        if seed_dir is None:
            seed_dir = settings.seed_dir
        if index_path is None:
            index_path = settings.cache_dir / "rag" / "chunks.jsonl"

    try:
        chunks, stats = ingest_paths(
            input_path=args.input,
            seed_dir=seed_dir,
            index_path=index_path,
            max_chars=args.max_chars,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ChunkingError, ChunkIntegrityError, ValueError) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    if stats is None:
        print(f"[DRY-RUN] Đã chia hợp lệ {len(chunks)} chunk từ {args.input}")
    else:
        print(
            f"[OK] Tổng {stats.total_chunks} chunk | "
            f"thêm mới: {stats.inserted} | giữ nguyên: {stats.unchanged} | "
            f"chỉ mục: {index_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
