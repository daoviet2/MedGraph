"""Unit test cho EvidenceExplainer và prompt explain/v1 (F-029)."""

import json
from datetime import date
from pathlib import Path

import pytest

from medgraph.llm.base import LLMError, LLMOutputError
from medgraph.llm.prompts import PromptError, PromptRegistry
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.rag import DocumentChunk, RetrievedChunk
from medgraph.models.schemas import Candidate, Claim, Entity, EntityType
from medgraph.rag.chunker import compute_chunk_id, compute_content_hash
from medgraph.rag.explainer import EvidenceExplainer


class RecordingFakeLLMClient(FakeLLMClient):
    """Mở rộng FakeLLMClient để ghi lại prompt đã render."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str, **kwargs):  # type: ignore[override]
        self.prompts.append(prompt)
        return super().complete(prompt, **kwargs)


def _sample_candidate() -> Candidate:
    return Candidate(
        disease_id="ICD10:J44.9",
        name_vi="Bệnh phổi tắc nghẽn mạn tính",
        likelihood=0.85,
        danger_level=2,
        matched_symptoms=["khó thở", "ho mạn tính"],
    )


def _sample_symptoms() -> list[Entity]:
    return [
        Entity(text="khó thở", type=EntityType.SYMPTOM, negated=False),
        Entity(text="ho kéo dài", type=EntityType.SYMPTOM, negated=False, duration_days=30),
    ]


def _sample_evidence() -> list[RetrievedChunk]:
    text = (
        "Người bệnh có triệu chứng hô hấp dai dẳng như khó thở, ho, khạc đờm "
        "cần được đo hô hấp ký sau test giãn phế quản."
    )
    chunk_id = compute_chunk_id("SRC:BYT_COPD_2023", "Tiêu chuẩn chẩn đoán", text)
    doc_chunk = DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        source_id="SRC:BYT_COPD_2023",
        year=2023,
        section="Tiêu chuẩn chẩn đoán",
        section_path=("Tiêu chuẩn chẩn đoán",),
        chunk_index=0,
        effective_from=date(2023, 7, 4),
        status="active",
        content_hash=compute_content_hash(text),
    )
    return [RetrievedChunk(chunk=doc_chunk, score=0.032, bm25_rank=1, embedding_rank=1)]


@pytest.mark.unit
def test_explain_prompt_contract_and_valid_claims() -> None:
    registry = PromptRegistry(Path("prompts"))
    template = registry.get("explain", "v1")
    assert template.output_schema == "ExplanationDraftBatch"
    assert "<evidence>" in template.body
    assert "tiếng Việt" in template.body
    assert "tránh kết luận chẩn đoán" in template.body.lower()

    evidence = _sample_evidence()
    expected_chunk_id = evidence[0].chunk.chunk_id
    payload = json.dumps(
        {
            "claims": [
                {
                    "text": (
                        "Triệu chứng khó thở và ho dai dẳng phù hợp với gợi ý cần đo hô hấp ký."
                    ),
                    "chunk_id": expected_chunk_id,
                }
            ]
        },
        ensure_ascii=False,
    )
    client = RecordingFakeLLMClient([payload])
    explainer = EvidenceExplainer(client, template)

    result = explainer.explain(_sample_candidate(), _sample_symptoms(), evidence)

    assert result.status == "generated"
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert isinstance(claim, Claim)
    assert claim.citation.chunk_id == expected_chunk_id
    # Model không được tự quyết định source_id hoặc supported
    assert claim.citation.source_id is None
    assert claim.citation.supported is None

    rendered_prompt = client.prompts[0]
    assert "<candidate>" in rendered_prompt
    assert "<symptoms>" in rendered_prompt
    assert expected_chunk_id in rendered_prompt


@pytest.mark.unit
def test_explain_empty_evidence_returns_insufficient_without_calling_llm() -> None:
    template = PromptRegistry(Path("prompts")).get("explain", "v1")
    client = FakeLLMClient(["{}"])
    explainer = EvidenceExplainer(client, template)

    result = explainer.explain(_sample_candidate(), _sample_symptoms(), [])

    assert result.status == "insufficient_evidence"
    assert result.claims == ()
    assert client.call_count == 0


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_json",
    [
        "not-json",
        '{"claims": [{"text": "Thiếu chunk_id"}]}',
        '{"claims": [{"chunk_id": "SRC:BYT_COPD_2023::123::456"}]}',
        (
            '{"claims": [{"text": "Tự gán source_id", '
            '"chunk_id": "c1", "source_id": "SRC:BYT_COPD_2023"}]}'
        ),
        '{"claims": [{"text": "Tự gán supported", "chunk_id": "c1", "supported": true}]}',
    ],
)
def test_explain_rejects_malformed_or_extra_fields_json(bad_json: str) -> None:
    template = PromptRegistry(Path("prompts")).get("explain", "v1")
    client = FakeLLMClient([bad_json])
    explainer = EvidenceExplainer(client, template)

    with pytest.raises(LLMOutputError):
        explainer.explain(_sample_candidate(), _sample_symptoms(), _sample_evidence())


@pytest.mark.unit
def test_explain_propagates_provider_error_distinct_from_insufficient_evidence() -> None:
    template = PromptRegistry(Path("prompts")).get("explain", "v1")
    # Queue rỗng làm FakeLLMClient ném LLMError (mô phỏng lỗi provider/mạng)
    client = FakeLLMClient([])
    explainer = EvidenceExplainer(client, template)

    with pytest.raises(LLMError):
        explainer.explain(_sample_candidate(), _sample_symptoms(), _sample_evidence())


@pytest.mark.unit
def test_explainer_rejects_wrong_prompt_schema() -> None:
    wrong_template = PromptRegistry(Path("prompts")).get("extract", "v1")
    client = FakeLLMClient([])

    with pytest.raises(PromptError):
        EvidenceExplainer(client, wrong_template)
