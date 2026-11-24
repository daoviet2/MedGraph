#!/usr/bin/env python3
"""Đo recall@1 của bốn cấu hình linker trên cùng tập mention."""

import argparse
import hashlib
import json
from pathlib import Path

from medgraph.config.linker import load_linker_settings
from medgraph.graph.seed_reader import read_seed
from medgraph.models.linking import CatalogEntry
from medgraph.models.schemas import Entity, EntityType
from medgraph.nlp.linker import BgeM3Encoder, HybridLinker
from medgraph.nlp.linker_eval import LinkingCase, score_linking


class SeedCatalog:
    def __init__(self) -> None:
        bundle = read_seed(Path("data/seed"), aliases_dir=Path("data/aliases_vi"))
        self.catalog = {
            EntityType.SYMPTOM: [
                CatalogEntry(
                    id=row.id,
                    type=EntityType.SYMPTOM,
                    name_vi=row.name_vi,
                    aliases_vi=tuple(row.aliases_vi),
                )
                for row in bundle.symptoms
                if row.review_status.value == "approved"
            ],
            EntityType.RISK: [
                CatalogEntry(id=row.id, type=EntityType.RISK, name_vi=row.name_vi)
                for row in bundle.risk_factors
                if row.review_status.value == "approved"
            ],
            EntityType.LAB: [
                CatalogEntry(id=row.id, type=EntityType.LAB, name_vi=row.name_vi)
                for row in bundle.lab_tests
                if row.review_status.value == "approved"
            ],
            EntityType.CONDITION: [
                CatalogEntry(
                    id=row.id,
                    type=EntityType.CONDITION,
                    name_vi=row.name_vi,
                    aliases_vi=tuple(row.aliases_vi),
                )
                for row in bundle.diseases
                if row.review_status.value == "approved"
            ],
        }
        self.parent_edges = [(edge.child_id, edge.parent_id) for edge in bundle.is_a]

    def entries(self, entity_type: EntityType) -> list[CatalogEntry]:
        return self.catalog.get(entity_type, [])

    def parents(self, symptom_id: str) -> list[tuple[str, int]]:
        direct = {parent for child, parent in self.parent_edges if child == symptom_id}
        second = {parent for child, parent in self.parent_edges if child in direct}
        return [(parent, 1) for parent in sorted(direct)] + [
            (parent, 2) for parent in sorted(second)
        ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--all-configs", action="store_true")
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()
    if not args.all_configs:
        parser.error("--all-configs is required")
    if args.k != 1:
        parser.error("F-022 linker emits one candidate; k must be 1")
    cases = [
        LinkingCase.model_validate_json(line)
        for line in args.cases.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    settings = load_linker_settings()
    dataset_hash = hashlib.sha256(args.cases.read_bytes()).hexdigest()[:12]
    catalog = SeedCatalog()
    encoder = BgeM3Encoder(settings.embedding_model)
    configurations = (
        ("alias", False, False, False),
        ("alias+BM25", True, False, False),
        ("alias+BM25+embedding", True, True, False),
        ("alias+BM25+embedding+IS_A", True, True, True),
    )
    print(
        f"cases={args.cases} sha256={dataset_hash} k={args.k} model={settings.embedding_model} "
        f"bm25_min={settings.bm25_min_score} embedding_min={settings.embedding_min_similarity}"
    )
    for name, use_bm25, use_embedding, expand_parents in configurations:
        linker = HybridLinker(
            catalog,
            encoder,
            bm25_min_score=settings.bm25_min_score,
            embedding_min_similarity=settings.embedding_min_similarity,
            use_bm25=use_bm25,
            use_embedding=use_embedding,
            expand_parents=expand_parents,
        )
        outputs = [linker.link(Entity(text=case.text, type=case.type)) for case in cases]
        metric = score_linking(cases, outputs, args.k)
        print(json.dumps({"config": name, **metric.model_dump()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
