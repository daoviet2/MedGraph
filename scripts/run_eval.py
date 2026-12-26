#!/usr/bin/env python3
"""CLI chạy đánh giá một hệ thống trên gold set / safety set và lưu kết quả ngoài git.

Sử dụng:
    python scripts/run_eval.py --set ranking --split dev --dry-run
    python scripts/run_eval.py --set safety --split test --max-cases 5 --dry-run
"""

import argparse
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from medgraph.config import get_settings
from medgraph.eval.datasets import (
    DATASET_FILENAMES,
    EvalReferenceCatalog,
    load_eval_jsonl,
    validate_eval_directory,
)
from medgraph.eval.runner import EvalRunner, compute_config_hash
from medgraph.graph.seed_reader import read_seed
from medgraph.models.eval import EvalSetType, EvalSplit
from medgraph.models.schemas import Result, Urgency


class _DryRunEchoSystem:
    """Hệ thống giả xác định dùng cho --dry-run kiểm tra luồng runner."""

    def __init__(self) -> None:
        self.name = "dry_run_echo"
        self.model_name = "none"
        self.prompt_versions: dict[str, str] = {}
        self.last_llm_calls = 0

    def run(self, text: str) -> Result:
        return Result(
            abstained=True,
            urgency=Urgency.SELF_CARE_INFO,
            disclaimer=f"Dry-run echo: {text[:40]}",
        )


def _git_commit_sha() -> str:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return proc.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _build_catalog(seed_dir: Path) -> EvalReferenceCatalog:
    bundle = read_seed(
        seed_dir,
        only=["sources", "diseases", "symptoms", "risk_factors", "lab_tests"],
    )
    return EvalReferenceCatalog(
        source_ids=frozenset(r.id for r in bundle.sources),
        disease_ids=frozenset(r.id for r in bundle.diseases),
        entity_ids=frozenset(
            [
                *(r.id for r in bundle.diseases),
                *(r.id for r in bundle.symptoms),
                *(r.id for r in bundle.risk_factors),
                *(r.id for r in bundle.lab_tests),
            ]
        ),
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm khởi chạy CLI đánh giá."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Chạy đánh giá hệ thống MedGraph.")
    parser.add_argument(
        "--set",
        dest="dataset",
        choices=[s.value for s in EvalSetType],
        required=True,
        help="Tập dữ liệu đánh giá (ner, ranking, qa, safety).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/eval"),
        help="Thư mục chứa các tệp JSONL đánh giá (mặc định: data/eval).",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="Split cần chạy (mặc định: dev).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports/eval"),
        help="Thư mục lưu kết quả JSONL ngoài git (mặc định: reports/eval).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed bootstrap (mặc định: 42).")
    parser.add_argument("--max-cases", type=int, default=None, help="Giới hạn số ca chạy thử.")
    parser.add_argument(
        "--allow-pending",
        action="store_true",
        help="Cho phép chạy cả case chưa approved (mặc định yêu cầu approved).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy thử luồng runner bằng hệ thống giả, không gọi LLM hay Neo4j.",
    )
    args = parser.parse_args(argv)

    set_type = EvalSetType(args.dataset)
    settings = get_settings()
    catalog = _build_catalog(settings.seed_dir)
    report_val = validate_eval_directory(
        args.data_dir,
        catalog,
        sets=[set_type],
        require_approved=not args.allow_pending,
    )
    if not report_val.is_valid:
        for err in report_val.errors:
            print(f"[{err.code}] {err.message}", file=sys.stderr)
        return 1

    file_path = args.data_dir / DATASET_FILENAMES[set_type]
    cases, _ = load_eval_jsonl(file_path, set_type)
    if args.split != "all":
        target_split = EvalSplit(args.split)
        cases = [c for c in cases if c.split == target_split]
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    if not args.dry_run:
        print(
            "LỖI: B0–B3 sẽ được ghép trong F-043; hiện dùng --dry-run để kiểm tra runner.",
            file=sys.stderr,
        )
        return 1

    system = _DryRunEchoSystem()
    cfg_hash = compute_config_hash(
        {
            "dataset": set_type.value,
            "split": args.split,
            "seed": args.seed,
            "system": system.name,
        }
    )
    out_file = args.output_dir / f"{set_type.value}_{args.split}_{system.name}.jsonl"
    runner = EvalRunner()
    run_report = runner.run(
        system,
        cases,
        dataset=set_type,
        commit_sha=_git_commit_sha(),
        config_hash=cfg_hash,
        output_path=out_file,
        bootstrap_seed=args.seed,
    )

    print(
        f"[OK] run_id={run_report.run_id} | cases={run_report.total_cases} | "
        f"errors={run_report.error_cases} | abstained={run_report.abstained_cases}"
    )
    for name, score in run_report.metrics.items():
        print(f"  - {name}: {score.value:.4f} ({score.numerator}/{score.denominator})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
