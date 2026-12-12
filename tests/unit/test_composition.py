"""Unit test cho composition root với fake dependency."""

from collections.abc import Sequence
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medgraph.api.main import create_app
from medgraph.composition import (
    CompositionConfigError,
    build_pipeline_resources,
    open_pipeline,
)
from medgraph.config.settings import Settings
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.linking import CatalogEntry
from medgraph.models.ranking import DiseaseEvidence, SymptomEvidence
from medgraph.models.schemas import EntityType, Provenance, Result
from medgraph.pipeline import AnalyzeInput


class _FakeDriver:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeRepo:
    def entries(self, entity_type: EntityType) -> Sequence[CatalogEntry]:
        if entity_type == EntityType.SYMPTOM:
            return [
                CatalogEntry(
                    id="HP:0012735",
                    type=EntityType.SYMPTOM,
                    name_vi="Ho kéo dài",
                    aliases_vi=("ho", "ho kéo dài"),
                )
            ]
        return []

    def parents(self, symptom_id: str) -> Sequence[tuple[str, int]]:
        return []

    def ranking_evidence(self) -> Sequence[DiseaseEvidence]:
        return [
            DiseaseEvidence(
                disease_id="ICD10:J44.9",
                name_vi="COPD",
                danger_level=2,
                cant_miss=False,
                symptoms=(
                    SymptomEvidence(
                        symptom_id="HP:0012735",
                        idf=1.5,
                        is_cardinal=True,
                        name_vi="Ho kéo dài",
                        weight=0.8,
                        provenance=Provenance.CURATED,
                        confidence=1.0,
                        source_id="SRC:BYT_COPD_2023",
                    ),
                ),
            )
        ]


class _FakeEncoder:
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0, 0.0] for _ in texts]


def _base_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "neo4j_uri": "bolt://localhost:7687",
        "neo4j_user": "neo4j",
        "neo4j_password": "secret",
        "llm_provider": "fake",
        "fpt_api_key": None,
        "ner_model": "model-ner-test",
        "explainer_model": "model-exp-test",
        "judge_model": "model-judge-test",
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.mark.unit
def test_build_pipeline_wires_configured_models_and_closes_driver(tmp_path: Path) -> None:
    seen_models: list[str] = []
    fake_driver = _FakeDriver()

    def llm_factory(cfg: Settings) -> FakeLLMClient:
        seen_models.append(cfg.fpt_model)
        return FakeLLMClient(
            [
                '{"entities": [{"text": "ho kéo dài", "type": "symptom", "negated": false}]}',
                '{"claims": []}',
                '{"verdict": "SUPPORTED", "reason": "ok"}',
            ]
        )

    settings = _base_settings(cache_dir=tmp_path / "cache")
    with open_pipeline(
        settings,
        repository=_FakeRepo(),
        encoder_factory=lambda _: _FakeEncoder(),
        llm_client_factory=llm_factory,
    ) as pipeline:
        result = pipeline.analyze(AnalyzeInput(text="Tôi bị ho kéo dài"))
        assert isinstance(result, Result)

    assert seen_models == ["model-ner-test", "model-exp-test", "model-judge-test"]

    resources = build_pipeline_resources(
        settings,
        driver_factory=lambda _: fake_driver,
        encoder_factory=lambda _: _FakeEncoder(),
        llm_client_factory=llm_factory,
    )
    assert not fake_driver.closed
    resources.close()
    assert fake_driver.closed


@pytest.mark.unit
def test_missing_required_settings_raises_typed_error(tmp_path: Path) -> None:
    with pytest.raises(CompositionConfigError, match="neo4j_uri"):
        build_pipeline_resources(
            _base_settings(neo4j_uri="   "),
            repository=_FakeRepo(),
            encoder_factory=lambda _: _FakeEncoder(),
        )

    with pytest.raises(CompositionConfigError, match="ner_model"):
        build_pipeline_resources(
            _base_settings(ner_model=""),
            repository=_FakeRepo(),
            encoder_factory=lambda _: _FakeEncoder(),
        )

    with pytest.raises(CompositionConfigError, match="fpt_api_key"):
        build_pipeline_resources(
            _base_settings(llm_provider="fpt", fpt_api_key=None),
            repository=_FakeRepo(),
            encoder_factory=lambda _: _FakeEncoder(),
        )

    missing_file = tmp_path / "missing_red_flags.yaml"
    with pytest.raises(CompositionConfigError, match="red_flags_config_path"):
        build_pipeline_resources(
            _base_settings(red_flags_config_path=missing_file),
            repository=_FakeRepo(),
            encoder_factory=lambda _: _FakeEncoder(),
        )


@pytest.mark.unit
def test_fastapi_lifespan_wires_pipeline_and_handles_analyze(tmp_path: Path) -> None:
    settings = _base_settings(cache_dir=tmp_path / "cache")
    app = create_app(
        settings=settings,
        repository=_FakeRepo(),
        encoder_factory=lambda _: _FakeEncoder(),
        llm_client_factory=lambda _: FakeLLMClient(
            ['{"entities": [{"text": "ho kéo dài", "type": "symptom", "negated": false}]}']
        ),
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        resp = client.post("/analyze", json={"text": "Tôi bị ho kéo dài"})
        assert resp.status_code == 200
        parsed = Result.model_validate(resp.json())
        assert parsed.disclaimer
