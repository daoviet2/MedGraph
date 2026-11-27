"""Điều phối extractor, linker và ranker qua dependency injection."""

from collections.abc import Callable, Sequence
from typing import Protocol

from medgraph.config.ranking import RankingSettings
from medgraph.models.extraction import ExtractionResult
from medgraph.models.linking import LinkedMention
from medgraph.models.query import QueryResult
from medgraph.models.ranking import DiseaseEvidence, RankingResult
from medgraph.nlp.linker import HybridLinker


class Extractor(Protocol):
    def extract(self, text: str) -> ExtractionResult: ...


class QueryPipeline:
    def __init__(
        self,
        extractor: Extractor,
        linker: HybridLinker,
        evidence: Callable[[], Sequence[DiseaseEvidence]],
        settings: RankingSettings,
        ranker: Callable[
            [Sequence[DiseaseEvidence], Sequence[LinkedMention], RankingSettings], RankingResult
        ],
    ) -> None:
        self._extractor = extractor
        self._linker = linker
        self._evidence = evidence
        self._settings = settings
        self._ranker = ranker

    def analyze(self, text: str) -> QueryResult:
        extraction = self._extractor.extract(text)
        links = tuple(self._linker.link(entity) for entity in extraction.entities)
        questions = tuple(link.clarification for link in links if link.clarification)
        ranking = (
            RankingResult(likely=(), cant_miss=())
            if questions
            else self._ranker(self._evidence(), links, self._settings)
        )
        return QueryResult(
            text=text,
            extraction=extraction,
            links=links,
            ranking=ranking,
            clarifications=questions,
        )
