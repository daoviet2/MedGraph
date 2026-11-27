"""CLI P2: một câu thật hoặc 10 câu fixture qua cùng pipeline."""

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import ValidationError

from medgraph.config.linker import load_linker_settings
from medgraph.config.ranking import load_ranking_settings
from medgraph.config.settings import get_settings
from medgraph.graph.connection import get_neo4j_driver, verify_connectivity
from medgraph.graph.ranking import rank_candidates
from medgraph.graph.repository import Neo4jGraphRepository
from medgraph.llm.base import LLMError
from medgraph.llm.factory import create_llm_client
from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.query import QueryFixtureCase, QueryFixtureGraph, QueryResult
from medgraph.models.ranking import DiseaseEvidence
from medgraph.nlp.extractor import EntityExtractor
from medgraph.nlp.linker import BgeM3Encoder, HybridLinker
from medgraph.nlp.query import QueryPipeline
from medgraph.nlp.query_fixture import FixtureCatalog, FixtureEncoder


def _pipeline(
    extractor: EntityExtractor,
    catalog: FixtureCatalog | Neo4jGraphRepository,
    encoder: FixtureEncoder | BgeM3Encoder,
    evidence: Callable[[], Sequence[DiseaseEvidence]],
) -> QueryPipeline:
    linker_settings = load_linker_settings()
    linker = HybridLinker(
        catalog,
        encoder,
        bm25_min_score=linker_settings.bm25_min_score,
        embedding_min_similarity=linker_settings.embedding_min_similarity,
    )
    return QueryPipeline(extractor, linker, evidence, load_ranking_settings(), rank_candidates)


def _read_cases(path: Path) -> tuple[QueryFixtureCase, ...]:
    with path.open(encoding="utf-8") as stream:
        cases = tuple(QueryFixtureCase.model_validate_json(line) for line in stream if line.strip())
    if len(cases) != 10 or len({case.case_id for case in cases}) != 10:
        raise ValueError("Fixture must contain exactly 10 distinct cases")
    return cases


def _check(case: QueryFixtureCase, result: QueryResult) -> bool:
    ids = tuple(link.entity.id for link in result.links)
    top = result.ranking.likely[0].disease_id if result.ranking.likely else None
    return (
        ids == case.expected_ids
        and top == case.expected_top
        and bool(result.clarifications) == case.expected_clarification
    )


def _run_fixture(args: argparse.Namespace) -> int:
    cases = _read_cases(args.cases or Path("tests/fixtures/query_vi.jsonl"))
    selected = (
        cases if args.text is None else tuple(case for case in cases if case.text == args.text)
    )
    if not selected:
        raise ValueError("Text is not present in the fixture cases")
    graph = QueryFixtureGraph.model_validate_json(args.graph_fixture.read_text(encoding="utf-8"))
    catalog = FixtureCatalog(graph)
    encoder = FixtureEncoder(graph)
    template = PromptRegistry().get("extract", "v1")
    failures = 0
    for case in selected:
        client = FakeLLMClient([case.extraction.model_dump_json()])
        pipeline = _pipeline(
            EntityExtractor(client, template), catalog, encoder, lambda: graph.evidence
        )
        result = pipeline.analyze(case.text)
        passed = _check(case, result)
        failures += not passed
        print(
            json.dumps(
                {
                    "case_id": case.case_id,
                    "passed": passed,
                    "result": result.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
        )
    print(
        json.dumps(
            {"cases": len(selected), "passed": len(selected) - failures, "failed": failures},
            ensure_ascii=False,
        )
    )
    return 0 if failures == 0 else 1


def _run_live(text: str) -> int:
    settings = get_settings()
    template = PromptRegistry().get("extract", "v1")
    extractor = EntityExtractor(create_llm_client(settings), template)
    linker_settings = load_linker_settings()
    with get_neo4j_driver(settings) as driver:
        if not verify_connectivity(driver):
            raise ValueError("Neo4j is unavailable; start the graph or use --fixture")
        repository = Neo4jGraphRepository(driver)
        pipeline = _pipeline(
            extractor,
            repository,
            BgeM3Encoder(linker_settings.embedding_model),
            repository.ranking_evidence,
        )
        result = pipeline.analyze(text)
    print(result.model_dump_json(indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MedGraph P2 educational query demo")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--text", help="One UTF-8 narrative")
    choice.add_argument("--cases", type=Path, help="Exactly 10 JSONL fixture cases")
    parser.add_argument("--fixture", action="store_true", help="Use fixed NER and graph data")
    parser.add_argument(
        "--graph-fixture", type=Path, default=Path("tests/fixtures/query_graph.json")
    )
    args = parser.parse_args()
    if args.cases and not args.fixture:
        parser.error("--cases requires --fixture")
    if args.text is not None and not args.text.strip():
        parser.error("--text must not be blank")
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        return _run_fixture(args) if args.fixture else _run_live(args.text)
    except (FileNotFoundError, ValueError, ValidationError, LLMError, OSError) as exc:
        parser.exit(2, f"Query failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
