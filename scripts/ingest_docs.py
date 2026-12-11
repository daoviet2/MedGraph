#!/usr/bin/env python3
"""Script nạp tài liệu y khoa theo mục vào kho chỉ mục chunk RAG.

Sử dụng:
    python scripts/ingest_docs.py --input tests/fixtures/rag_docs
    python scripts/ingest_docs.py --manifest data/corpus/manifest.yaml --dry-run
    python scripts/ingest_docs.py --manifest data/corpus/manifest.yaml
"""

import argparse
import sys
import unicodedata
from collections import defaultdict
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
from medgraph.rag.manifest import (
    ManifestError,
    ManifestSourceError,
    load_manifest,
    validate_manifest,
)
from medgraph.rag.store import ChunkIntegrityError, JsonlChunkStore
from medgraph.rag.validity import is_chunk_valid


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


def _load_sources_and_diseases(seed_dir: Path) -> tuple[dict[str, SourceDocRecord], frozenset[str]]:
    sources_csv = seed_dir / "sources.csv"
    if not sources_csv.exists():
        raise FileNotFoundError(f"Không tìm thấy sổ nguồn sources.csv tại: {sources_csv}")
    bundle = read_seed(seed_dir, only=["sources", "diseases"])
    sources = {src.id: src for src in bundle.sources}
    diseases = frozenset(row.id for row in bundle.diseases)
    return sources, diseases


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


def ingest_manifest(
    *,
    manifest_path: Path,
    seed_dir: Path,
    index_path: Path,
    repo_root: Path = Path("."),
    max_chars: int = 800,
    dry_run: bool = False,
) -> tuple[list[DocumentChunk], IngestStats | None, list[str]]:
    """Kiểm tra manifest và nạp các tài liệu hợp lệ vào JsonlChunkStore."""
    sources, disease_ids = _load_sources_and_diseases(seed_dir)
    manifest = load_manifest(manifest_path)
    uncovered_diseases = validate_manifest(
        manifest,
        repo_root=repo_root,
        sources=sources,
        disease_ids=disease_ids,
    )
    chunker = SectionChunker(max_chars=max_chars)

    all_chunks: list[DocumentChunk] = []
    for entry in manifest.documents:
        doc_file = repo_root / entry.path
        raw_text = doc_file.read_text(encoding="utf-8")
        meta, body = parse_markdown_front_matter(raw_text)
        front_source_id = meta.get("source_id")
        if front_source_id is not None and front_source_id != entry.source_id:
            raise ManifestSourceError(
                f"Tệp '{entry.path}' có front-matter source_id='{front_source_id}' "
                f"khác với manifest ('{entry.source_id}')"
            )
        doc_version = meta.get("doc_version")
        doc = RawSourceDocument(
            source_id=entry.source_id,
            content=body,
            doc_version=str(doc_version) if doc_version is not None else None,
        )
        chunks = chunker.chunk_document(doc, sources)
        if entry.selected_sections:
            allowed_sections = {
                unicodedata.normalize("NFC", sec).strip() for sec in entry.selected_sections
            }
            chunks = [c for c in chunks if c.section in allowed_sections]
            found_sections = {c.section for c in chunks}
            missing = sorted(allowed_sections - found_sections)
            if missing:
                raise ManifestError(
                    f"Tài liệu '{entry.path}' thiếu mục đã chọn trong manifest: {missing}"
                )
        all_chunks.extend(chunks)

    if dry_run:
        return all_chunks, None, uncovered_diseases

    store = JsonlChunkStore(index_path)
    stats = store.upsert(all_chunks)
    return all_chunks, stats, uncovered_diseases


def _print_chunk_summary(chunks: Sequence[DocumentChunk]) -> None:
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: {"valid": 0, "inactive": 0})
    for chunk in chunks:
        bucket = "valid" if is_chunk_valid(chunk) else "inactive"
        by_source[chunk.source_id][bucket] += 1

    print("Thống kê chunk theo nguồn và hiệu lực:")
    for source_id in sorted(by_source):
        counts = by_source[source_id]
        total = counts["valid"] + counts["inactive"]
        print(
            f"  - {source_id}: tổng={total} "
            f"(còn hiệu lực={counts['valid']}, hết hiệu lực/superseded={counts['inactive']})"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm khởi chạy CLI nạp tài liệu bằng chứng."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Chia tài liệu y khoa theo mục và lập chỉ mục bằng chứng RAG."
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        type=Path,
        help="Tệp .md hoặc thư mục chứa tài liệu .md có front-matter source_id.",
    )
    source_group.add_argument(
        "--manifest",
        type=Path,
        help="Đường dẫn tệp manifest YAML (vd: data/corpus/manifest.yaml).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Thư mục gốc repo để giải quyết đường dẫn trong manifest (mặc định: .).",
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
        if args.manifest is not None:
            chunks, stats, uncovered = ingest_manifest(
                manifest_path=args.manifest,
                seed_dir=seed_dir,
                index_path=index_path,
                repo_root=args.repo_root,
                max_chars=args.max_chars,
                dry_run=args.dry_run,
            )
            _print_chunk_summary(chunks)
            print(f"Bệnh trong graph chưa có tài liệu bao phủ: {len(uncovered)} bệnh")
        else:
            chunks, stats = ingest_paths(
                input_path=args.input,
                seed_dir=seed_dir,
                index_path=index_path,
                max_chars=args.max_chars,
                dry_run=args.dry_run,
            )
    except (
        FileNotFoundError,
        ChunkingError,
        ChunkIntegrityError,
        ManifestError,
        ValueError,
    ) as exc:
        print(f"LỖI: {exc}", file=sys.stderr)
        return 1

    if stats is None:
        target = args.manifest if args.manifest is not None else args.input
        print(f"[DRY-RUN] Đã chia hợp lệ {len(chunks)} chunk từ {target}")
    else:
        print(
            f"[OK] Tổng {stats.total_chunks} chunk | "
            f"thêm mới: {stats.inserted} | giữ nguyên: {stats.unchanged} | "
            f"chỉ mục: {index_path}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
