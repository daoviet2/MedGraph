"""Integration test cho composition root nối POST /analyze với graph seed Neo4j."""

from collections.abc import Sequence

import pytest
from fastapi.testclient import TestClient

from medgraph.api.main import create_app
from medgraph.config.settings import Settings, get_settings
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.schemas import Result


class _StaticFakeEncoder:
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


@pytest.mark.integration
def test_post_analyze_on_seeded_neo4j_with_fake_llm(neo4j_available: bool) -> None:
    """Kiểm tra POST /analyze qua composition root trên graph seed (chỉ đọc, không xóa)."""
    if not neo4j_available:
        pytest.skip("Neo4j không khả dụng.")

    base = get_settings()
    settings = base.model_copy(update={"llm_provider": "fake", "fpt_api_key": None})

    def fake_llm_factory(_cfg: Settings) -> FakeLLMClient:
        return FakeLLMClient(
            [
                '{"entities": [{"text": "ho kéo dài", "type": "symptom", "negated": false}]}',
                '{"claims": []}',
                '{"verdict": "INSUFFICIENT", "reason": "fake"}',
            ]
        )

    app = create_app(
        settings=settings,
        encoder_factory=lambda _: _StaticFakeEncoder(),
        llm_client_factory=fake_llm_factory,
    )

    with TestClient(app) as client:
        response = client.post("/analyze", json={"text": "Tôi bị ho kéo dài 2 tuần"})
        assert response.status_code == 200
        result = Result.model_validate(response.json())
        assert result.disclaimer
        assert result.urgency is not None
