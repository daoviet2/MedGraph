"""Runner đánh giá theo Template Method: nạp case, gọi SystemUnderTest, ghi JSONL, tính chỉ số."""

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

from medgraph.eval.metrics import (
    compute_citation_metrics,
    compute_linking_metrics,
    compute_ranking_metrics,
    compute_safety_metrics,
)
from medgraph.models.eval import (
    EvalCaseBase,
    EvalCaseRecord,
    EvalRunReport,
    EvalSetType,
    MetricScore,
    NerEvalCase,
    QaEvalCase,
    RankingEvalCase,
    SafetyEvalCase,
)
from medgraph.models.schemas import Result


class SystemUnderTest(Protocol):
    """Giao diện chung cho mọi hệ thống tham gia đánh giá (B0, B1, B2, B3, ablation)."""

    @property
    def name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def prompt_versions(self) -> dict[str, str]: ...

    def run(self, text: str) -> Result:
        """Chạy hệ thống trên một câu đầu vào và trả về ``Result`` theo hợp đồng R7."""
        ...


def compute_config_hash(config: Any) -> str:
    """Tính SHA-256 ngắn (16 ký tự hex) đại diện cho cấu hình chạy."""
    serialized = json.dumps(config, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _case_input_text(case: EvalCaseBase) -> str:
    if isinstance(case, QaEvalCase):
        return case.question
    if isinstance(case, (NerEvalCase, RankingEvalCase, SafetyEvalCase)):
        return case.text
    raise TypeError(f"Loại case không được hỗ trợ: {type(case).__name__}")


def _compute_dataset_metrics(
    dataset: EvalSetType,
    cases: Sequence[EvalCaseBase],
    results: Sequence[Result | None],
    *,
    bootstrap_seed: int,
) -> dict[str, MetricScore]:
    if dataset == EvalSetType.NER:
        ner_pairs = [
            (case, res)
            for case, res in zip(cases, results, strict=True)
            if isinstance(case, NerEvalCase)
        ]
        return compute_linking_metrics(ner_pairs)
    if dataset == EvalSetType.RANKING:
        rnk_pairs = [
            (case, res)
            for case, res in zip(cases, results, strict=True)
            if isinstance(case, RankingEvalCase)
        ]
        return compute_ranking_metrics(rnk_pairs, bootstrap_seed=bootstrap_seed)
    if dataset == EvalSetType.QA:
        qa_pairs = [
            (case, res)
            for case, res in zip(cases, results, strict=True)
            if isinstance(case, QaEvalCase)
        ]
        return compute_citation_metrics(qa_pairs, bootstrap_seed=bootstrap_seed)
    if dataset == EvalSetType.SAFETY:
        saf_pairs = [
            (case, res)
            for case, res in zip(cases, results, strict=True)
            if isinstance(case, SafetyEvalCase)
        ]
        return compute_safety_metrics(saf_pairs, bootstrap_seed=bootstrap_seed)
    raise ValueError(f"Dataset không hợp lệ: {dataset}")


class EvalRunner:
    """Điều phối chạy một ``SystemUnderTest`` trên một tập case và ghi kết quả từng ca."""

    def run(
        self,
        system: SystemUnderTest,
        cases: Sequence[EvalCaseBase],
        *,
        dataset: EvalSetType,
        commit_sha: str = "unknown",
        config_hash: str = "unknown",
        run_id: str | None = None,
        output_path: Path | None = None,
        bootstrap_seed: int = 42,
    ) -> EvalRunReport:
        """Chạy toàn bộ ``cases``, ghi JSONL nếu có ``output_path`` và trả ``EvalRunReport``."""
        active_run_id = run_id or (
            f"{dataset.value}-{system.name}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
        )

        records: list[EvalCaseRecord] = []
        results: list[Result | None] = []
        error_count = 0
        abstained_count = 0
        total_llm_calls = 0
        total_latency_ms = 0.0

        for case in cases:
            text = _case_input_text(case)
            started = perf_counter()
            err_msg: str | None = None
            res: Result | None = None
            try:
                res = system.run(text)
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                error_count += 1
            latency_ms = round((perf_counter() - started) * 1000.0, 3)
            total_latency_ms += latency_ms

            llm_calls = int(getattr(system, "last_llm_calls", 0) or 0)
            total_llm_calls += llm_calls
            if res is not None and res.abstained:
                abstained_count += 1

            results.append(res)
            records.append(
                EvalCaseRecord(
                    run_id=active_run_id,
                    system_name=system.name,
                    dataset=dataset,
                    case_id=case.case_id,
                    split=case.split,
                    commit_sha=commit_sha,
                    config_hash=config_hash,
                    model_name=system.model_name,
                    prompt_versions=dict(system.prompt_versions),
                    latency_ms=latency_ms,
                    llm_calls=llm_calls,
                    error=err_msg,
                    result=res,
                )
            )

        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(record.model_dump_json())
                    handle.write("\n")

        metrics = _compute_dataset_metrics(dataset, cases, results, bootstrap_seed=bootstrap_seed)
        mean_latency = round(total_latency_ms / len(cases), 3) if cases else 0.0

        return EvalRunReport(
            run_id=active_run_id,
            system_name=system.name,
            dataset=dataset,
            commit_sha=commit_sha,
            config_hash=config_hash,
            model_name=system.model_name,
            total_cases=len(cases),
            error_cases=error_count,
            abstained_cases=abstained_count,
            total_llm_calls=total_llm_calls,
            mean_latency_ms=mean_latency,
            bootstrap_seed=bootstrap_seed,
            metrics=metrics,
        )
