"""Unit test cho EvalRunner và scripts/run_eval.py (F-042)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from medgraph.eval.runner import EvalRunner, compute_config_hash
from medgraph.models.eval import (
    EvalCaseRecord,
    EvalSetType,
    EvalSplit,
    RankingEvalCase,
)
from medgraph.models.schemas import Candidate, Provenance, Result, ReviewStatus, Urgency


class _FakeEvalSystem:
    def __init__(self, *, fail_on_substring: str | None = None) -> None:
        self.name = "fake_b3"
        self.model_name = "FakeModel-1"
        self.prompt_versions = {"extract": "v1", "explain": "v1"}
        self.last_llm_calls = 0
        self._fail_on = fail_on_substring

    def run(self, text: str) -> Result:
        self.last_llm_calls = 2
        if self._fail_on and self._fail_on in text:
            raise RuntimeError("Simulated provider error")
        return Result(
            abstained=False,
            urgency=Urgency.MONITOR,
            likely=[
                Candidate(
                    disease_id="ICD10:J18.9",
                    name_vi="Viêm phổi",
                    likelihood=0.9,
                    danger_level=2,
                )
            ],
            disclaimer="ok",
        )


def _sample_cases() -> list[RankingEvalCase]:
    return [
        RankingEvalCase(
            case_id="R-1",
            split=EvalSplit.DEV,
            source_id="SRC:MANUAL_CURATION",
            provenance=Provenance.CURATED,
            review_status=ReviewStatus.APPROVED,
            dataset_version="1.0.0",
            text="Sốt cao ho đờm",
            acceptable_disease_ids=("ICD10:J18.9",),
            expected_urgency=Urgency.MONITOR,
        ),
        RankingEvalCase(
            case_id="R-2",
            split=EvalSplit.DEV,
            source_id="SRC:MANUAL_CURATION",
            provenance=Provenance.CURATED,
            review_status=ReviewStatus.APPROVED,
            dataset_version="1.0.0",
            text="TRIGGER_ERROR ho khan",
            acceptable_disease_ids=("ICD10:J20.9",),
            expected_urgency=Urgency.MONITOR,
        ),
    ]


@pytest.mark.unit
def test_eval_runner_records_jsonl_handles_errors_and_reproduces_ci(tmp_path: Path) -> None:
    cases = _sample_cases()
    system = _FakeEvalSystem(fail_on_substring="TRIGGER_ERROR")
    out_path = tmp_path / "run_1.jsonl"
    cfg_hash = compute_config_hash({"tau_low": 0.5})

    runner = EvalRunner()
    report_1 = runner.run(
        system,
        cases,
        dataset=EvalSetType.RANKING,
        commit_sha="abc1234",
        config_hash=cfg_hash,
        run_id="run-fixed-001",
        output_path=out_path,
        bootstrap_seed=42,
    )
    report_2 = runner.run(
        system,
        cases,
        dataset=EvalSetType.RANKING,
        commit_sha="abc1234",
        config_hash=cfg_hash,
        run_id="run-fixed-001",
        bootstrap_seed=42,
    )

    assert report_1.total_cases == 2
    assert report_1.error_cases == 1
    assert report_1.total_llm_calls == 4
    # Ca lỗi vẫn được tính vào mẫu số: 1/2 = 0.5
    assert report_1.metrics["top_1"].denominator == 2
    assert report_1.metrics["top_1"].value == pytest.approx(0.5)
    assert report_1.metrics["top_1"] == report_2.metrics["top_1"]

    lines = [line for line in out_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    rec_1 = EvalCaseRecord.model_validate_json(lines[0])
    rec_2 = EvalCaseRecord.model_validate_json(lines[1])
    assert rec_1.run_id == "run-fixed-001"
    assert rec_1.commit_sha == "abc1234"
    assert rec_1.config_hash == cfg_hash
    assert rec_1.model_name == "FakeModel-1"
    assert rec_1.prompt_versions == {"extract": "v1", "explain": "v1"}
    assert rec_1.error is None and rec_1.result is not None
    assert rec_2.error is not None and "RuntimeError" in rec_2.error and rec_2.result is None


@pytest.mark.unit
def test_run_eval_cli_dry_run_on_mini_fixture(tmp_path: Path) -> None:
    out_dir = tmp_path / "reports"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/run_eval.py",
            "--set",
            "safety",
            "--data-dir",
            "tests/fixtures/eval_mini/valid",
            "--split",
            "test",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0
    assert "[OK]" in proc.stdout
    out_file = out_dir / "safety_test_dry_run_echo.jsonl"
    assert out_file.exists()
    records = [
        json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines() if line
    ]
    assert len(records) == 2
