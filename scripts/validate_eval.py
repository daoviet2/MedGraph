#!/usr/bin/env python3
"""Kiểm tra toàn vẹn các bộ dữ liệu đánh giá (gold_ner, gold_ranking, gold_qa, safety_set).

Sử dụng:
    python scripts/validate_eval.py --data-dir data/eval
    python scripts/validate_eval.py --data-dir tests/fixtures/eval_mini/valid
    python scripts/validate_eval.py --data-dir data/eval --set qa --chunks .cache/rag/chunks.jsonl
    python scripts/validate_eval.py --data-dir data/eval --require-approved
"""

import argparse
import sys
from pathlib import Path

from medgraph.config import get_settings
from medgraph.eval.datasets import (
    DATASET_FILENAMES,
    EvalReferenceCatalog,
    validate_eval_directory,
)
from medgraph.graph.seed_reader import read_seed
from medgraph.models.eval import EvalSetType
from medgraph.rag.store import JsonlChunkStore


def _build_catalog(seed_dir: Path) -> EvalReferenceCatalog:
    bundle = read_seed(
        seed_dir, only=["sources", "diseases", "symptoms", "risk_factors", "lab_tests"]
    )
    source_ids = frozenset(row.id for row in bundle.sources)
    disease_ids = frozenset(row.id for row in bundle.diseases)
    entity_ids = frozenset(
        [
            *(row.id for row in bundle.diseases),
            *(row.id for row in bundle.symptoms),
            *(row.id for row in bundle.risk_factors),
            *(row.id for row in bundle.lab_tests),
        ]
    )
    return EvalReferenceCatalog(
        source_ids=source_ids,
        disease_ids=disease_ids,
        entity_ids=entity_ids,
    )


def _parse_sets(raw_sets: str | None) -> list[EvalSetType] | None:
    if not raw_sets:
        return None
    result: list[EvalSetType] = []
    for item in raw_sets.split(","):
        cleaned = item.strip().lower()
        if cleaned:
            result.append(EvalSetType(cleaned))
    return result or None


def main() -> int:
    """Điểm khởi chạy CLI kiểm tra dữ liệu đánh giá."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="Kiểm tra toàn vẹn gold set và safety set của MedGraph."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/eval"),
        help="Thư mục chứa các tệp JSONL đánh giá (mặc định: data/eval).",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=None,
        help="Thư mục dữ liệu seed (mặc định lấy từ Settings).",
    )
    parser.add_argument(
        "--set",
        dest="sets",
        type=str,
        default=None,
        help="Giới hạn tập cần kiểm tra (ner,ranking,qa,safety).",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=None,
        help="Đường dẫn kho chunk JSONL để kiểm tra chunk_id của tập QA.",
    )
    parser.add_argument(
        "--require-approved",
        action="store_true",
        help="Bắt buộc mọi case phải có review_status=approved.",
    )
    args = parser.parse_args()

    if not args.data_dir.exists():
        print(f"LỖI: Thư mục dữ liệu đánh giá không tồn tại: {args.data_dir}", file=sys.stderr)
        return 1

    seed_dir = args.seed_dir if args.seed_dir is not None else get_settings().seed_dir
    if not seed_dir.exists():
        print(f"LỖI: Thư mục seed không tồn tại: {seed_dir}", file=sys.stderr)
        return 1

    try:
        target_sets = _parse_sets(args.sets)
    except ValueError as exc:
        print(f"LỖI: Giá trị --set không hợp lệ: {exc}", file=sys.stderr)
        return 1

    chunk_lookup = None
    if args.chunks is not None:
        if not args.chunks.exists():
            print(f"LỖI: Tệp kho chunk không tồn tại: {args.chunks}", file=sys.stderr)
            return 1
        chunk_lookup = JsonlChunkStore(args.chunks)

    catalog = _build_catalog(seed_dir)
    report = validate_eval_directory(
        args.data_dir,
        catalog,
        sets=target_sets,
        chunk_lookup=chunk_lookup,
        require_approved=args.require_approved,
    )

    print(f"Thống kê dữ liệu đánh giá tại: {args.data_dir}")
    for stat in report.stats:
        filename = DATASET_FILENAMES[stat.dataset]
        if not stat.file_present:
            print(f"  - [{stat.dataset.value}] BỎ QUA (chưa có tệp {filename})")
            continue
        splits = ", ".join(f"{k}={v}" for k, v in stat.by_split.items()) or "trống"
        reviews = ", ".join(f"{k}={v}" for k, v in stat.by_review_status.items()) or "trống"
        extra = ""
        if stat.by_category:
            cats = ", ".join(f"{k}={v}" for k, v in stat.by_category.items())
            extra = f" | nhóm: {cats}"
        print(
            f"  - [{stat.dataset.value}] tổng={stat.total} | "
            f"split: {splits} | rà soát: {reviews}{extra}"
        )

    if not report.has_any_file:
        print(
            "\nLỖI: Không tìm thấy tệp dữ liệu đánh giá nào để kiểm tra (không coi là đạt).",
            file=sys.stderr,
        )
        return 1

    if report.errors:
        print(f"\nPhát hiện {len(report.errors)} lỗi:", file=sys.stderr)
        for err in report.errors:
            loc = f"{err.dataset}/{err.case_id}" if err.case_id else err.dataset
            print(f"  [{err.code}] ({loc}) {err.message}", file=sys.stderr)
        return 1

    print("\n[OK] Dữ liệu đánh giá hợp lệ.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
