"""Adapter cố định cho catalog và embedding trong demo F-026."""

from collections.abc import Sequence

from medgraph.models.aliases import normalize_alias
from medgraph.models.linking import CatalogEntry
from medgraph.models.query import QueryFixtureGraph
from medgraph.models.schemas import EntityType


class FixtureCatalog:
    def __init__(self, graph: QueryFixtureGraph) -> None:
        self._graph = graph

    def entries(self, entity_type: EntityType) -> Sequence[CatalogEntry]:
        return tuple(entry for entry in self._graph.entries if entry.type == entity_type)

    def parents(self, symptom_id: str) -> Sequence[tuple[str, int]]:
        return tuple(
            (path.parent_id, path.hops)
            for path in self._graph.parents
            if path.child_id == symptom_id
        )


class FixtureEncoder:
    def __init__(self, graph: QueryFixtureGraph) -> None:
        self._vectors = {normalize_alias(item.text): item.values for item in graph.vectors}
        dimensions = {len(item.values) for item in graph.vectors}
        if len(dimensions) != 1 or not dimensions.pop():
            raise ValueError("Fixture vectors need one nonempty dimension")
        self._dimension = len(graph.vectors[0].values)

    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return tuple(
            self._vectors.get(normalize_alias(text), (0.0,) * self._dimension) for text in texts
        )
