"""CLI F-026 chạy trọn pipeline trên 10 câu và một câu fixture."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from medgraph.models.query import QueryFixtureGraph

pytestmark = pytest.mark.unit
ROOT = Path(__file__).resolve().parents[2]
CASES = Path("tests/fixtures/query_vi.jsonl")


def _run(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    environment["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, "scripts/query.py", *arguments],
        cwd=ROOT,
        env=environment,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=False,
    )


def test_ten_cases_pass_through_linker_and_ranker() -> None:
    process = _run("--fixture", "--cases", str(CASES))
    assert process.returncode == 0, process.stderr
    rows = [json.loads(line) for line in process.stdout.splitlines()]
    assert len(rows) == 11
    assert rows[-1] == {"cases": 10, "passed": 10, "failed": 0}
    assert all(row["passed"] for row in rows[:-1])
    by_id = {row["case_id"]: row["result"] for row in rows[:-1]}
    assert len(by_id) == 10
    assert by_id["C01"]["ranking"]["likely"][0]["disease_id"] == "ICD10:J18.9"
    assert by_id["C01"]["ranking"]["cant_miss"][0]["disease_id"] == "ICD10:J18.9"
    assert by_id["C02"]["links"][0]["parents"] == [
        {"id": "HP:0012735", "hops": 1, "negated": False}
    ]
    assert by_id["C03"]["links"][0]["entity"]["negated"] is True
    assert by_id["C02"]["extraction"]["entities"][0]["duration_days"] == 3
    assert by_id["C06"]["links"][0]["entity"]["value"] == 96
    assert by_id["C07"]["links"][0]["method"] == "bm25"
    assert by_id["C08"]["links"][0]["method"] == "embedding"
    assert by_id["C09"]["links"][0]["entity"]["id"] is None
    assert by_id["C09"]["ranking"] == {"likely": [], "cant_miss": []}
    assert by_id["C09"]["clarifications"]
    assert "không phải chẩn đoán" in by_id["C01"]["notice"]


def test_one_sentence_fixture_entry_point() -> None:
    process = _run("--fixture", "--text", "Tôi ho khan 3 ngày.")
    assert process.returncode == 0, process.stderr
    result, summary = (json.loads(line) for line in process.stdout.splitlines())
    assert result["case_id"] == "C02"
    assert result["result"]["ranking"]["likely"][0]["disease_id"] == "ICD10:J20.9"
    assert summary == {"cases": 1, "passed": 1, "failed": 0}


@pytest.mark.parametrize(
    "arguments",
    [
        ("--fixture", "--text", "Câu không có trong fixture"),
        ("--fixture", "--text", " "),
        ("--cases", str(CASES)),
        ("--fixture", "--cases", "tests/fixtures/missing.jsonl"),
    ],
)
def test_invalid_cli_input_has_nonzero_exit(arguments: tuple[str, ...]) -> None:
    process = _run(*arguments)
    assert process.returncode != 0
    assert process.stderr


def test_fixture_evidence_sources_exist() -> None:
    graph = QueryFixtureGraph.model_validate_json(
        (ROOT / "tests/fixtures/query_graph.json").read_text(encoding="utf-8")
    )
    with (ROOT / "data/seed/sources.csv").open(newline="", encoding="utf-8") as stream:
        source_ids = {row["id"] for row in csv.DictReader(stream)}
    assert all(
        edge.source_id in source_ids
        for disease in graph.evidence
        for edge in (*disease.symptoms, *disease.risks)
    )
