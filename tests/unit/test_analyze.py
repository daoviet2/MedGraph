"""Unit test qua endpoint POST /analyze cho mọi nhánh thành công, abstain và lỗi LLM (F-033)."""

import json
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from medgraph.api.main import create_app
from medgraph.config.ranking import RankingSettings
from medgraph.llm.base import LLMError
from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.linking import CatalogEntry
from medgraph.models.rag import DocumentChunk, SupportVerdict
from medgraph.models.ranking import DiseaseEvidence, SymptomEvidence
from medgraph.models.schemas import EntityType, Provenance, Result, Urgency
from medgraph.nlp.extractor import EntityExtractor
from medgraph.nlp.linker import HybridLinker
from medgraph.pipeline import MedGraphPipeline
from medgraph.rag.chunker import compute_chunk_id, compute_content_hash
from medgraph.rag.explainer import EvidenceExplainer
from medgraph.rag.retriever import HybridEvidenceRetriever
from medgraph.rag.store import InMemoryChunkStore
from medgraph.rag.validator import CitationValidator
from medgraph.safety.red_flags import RedFlagEngine, load_red_flag_config

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[2]


class _StaticCatalog:
    def entries(self, entity_type: EntityType) -> Sequence[CatalogEntry]:
        if entity_type == EntityType.SYMPTOM:
            return (
                CatalogEntry(
                    id="HP:0002105",
                    type=EntityType.SYMPTOM,
                    name_vi="ho ra máu",
                    aliases_vi=("khạc ra máu",),
                ),
                CatalogEntry(
                    id="HP:0012735",
                    type=EntityType.SYMPTOM,
                    name_vi="ho",
                    aliases_vi=("ho khan",),
                ),
            )
        return ()

    def parents(self, symptom_id: str) -> Sequence[tuple[str, int]]:
        return ()


class _FixedEncoder:
    def encode(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return [[1.0, 0.0] for _ in texts]


class _CountingJudge:
    def __init__(self, verdict: SupportVerdict | None = None, *, raise_error: bool = False) -> None:
        self._verdict = verdict or SupportVerdict.SUPPORTED
        self._raise_error = raise_error
        self.calls = 0

    @property
    def evaluator_version(self) -> str:
        return "counting-judge:v1"

    def judge(self, claim_text: str, evidence_text: str) -> SupportVerdict:
        self.calls += 1
        if self._raise_error:
            raise LLMError("Judge provider timeout")
        return self._verdict


def _ranking_settings(**updates: float | int) -> RankingSettings:
    values: dict[str, float | int] = {
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 1.0,
        "decay": 0.7,
        "auto_extracted_confidence": 0.5,
        "missing_cardinal_penalty": 0.2,
        "negated_cardinal_penalty": 0.4,
        "tau_min": 0.1,
        "tau_low": 0.5,
        "delta": 0.15,
        "top_k": 5,
    }
    values.update(updates)
    return RankingSettings(**values)


def _sample_chunk() -> DocumentChunk:
    text = (
        "Người bệnh có triệu chứng ho ra máu hoặc ho kéo dài cần được đánh giá "
        "ngay nguy cơ lao phổi và viêm phổi nặng."
    )
    return DocumentChunk(
        chunk_id=compute_chunk_id("SRC:WHO_TB_2022", "Chẩn đoán", text),
        text=text,
        source_id="SRC:WHO_TB_2022",
        year=2022,
        section="Chẩn đoán",
        section_path=("Chẩn đoán",),
        chunk_index=0,
        effective_from=date(2022, 1, 1),
        status="active",
        content_hash=compute_content_hash(text),
    )


def _sample_diseases(*, weak: bool = False) -> list[DiseaseEvidence]:
    idf_val = 0.2 if weak else 1.5
    return [
        DiseaseEvidence(
            disease_id="ICD10:A15",
            name_vi="Lao phổi",
            danger_level=3,
            cant_miss=True,
            symptoms=(
                SymptomEvidence(
                    symptom_id="HP:0002105",
                    idf=idf_val,
                    is_cardinal=False,
                    weight=1.0,
                    confidence=1.0,
                    provenance=Provenance.CURATED,
                    source_id="SRC:WHO_TB_2022",
                    name_vi="ho ra máu",
                ),
            ),
        )
    ]


def _build_client(
    *,
    extractor_responses: list[str],
    explainer_responses: list[str],
    judge: _CountingJudge,
    chunks: list[DocumentChunk] | None = None,
    diseases: list[DiseaseEvidence] | None = None,
) -> tuple[TestClient, FakeLLMClient, FakeLLMClient]:
    registry = PromptRegistry(_REPO_ROOT / "prompts")
    red_flag_engine = RedFlagEngine(load_red_flag_config(_REPO_ROOT / "config" / "red_flags.yaml"))

    ext_client = FakeLLMClient(extractor_responses)
    exp_client = FakeLLMClient(explainer_responses)
    extractor = EntityExtractor(ext_client, registry.get("extract", "v1"))
    explainer = EvidenceExplainer(exp_client, registry.get("explain", "v1"))

    linker = HybridLinker(
        _StaticCatalog(),
        _FixedEncoder(),
        bm25_min_score=0.5,
        embedding_min_similarity=0.78,
    )
    store = InMemoryChunkStore(chunks if chunks is not None else [_sample_chunk()])
    retriever = HybridEvidenceRetriever(store=store, encoder=_FixedEncoder())
    validator = CitationValidator(store=store, judge=judge)

    pipeline = MedGraphPipeline(
        red_flag_engine=red_flag_engine,
        extractor=extractor,
        linker=linker,
        evidence_provider=lambda: diseases if diseases is not None else _sample_diseases(),
        ranking_settings=_ranking_settings(),
        retriever=retriever,
        explainer=explainer,
        validator=validator,
    )
    return TestClient(create_app(pipeline)), ext_client, exp_client


def test_post_analyze_success_with_verified_claim_and_red_flag() -> None:
    chunk = _sample_chunk()
    ner_json = json.dumps(
        {
            "entities": [
                {"text": "ho ra máu", "id": None, "type": "symptom", "negated": False},
            ]
        },
        ensure_ascii=False,
    )
    explain_json = json.dumps(
        {
            "claims": [
                {
                    "text": "Ho ra máu là dấu hiệu cần đánh giá ngay nguy cơ lao phổi.",
                    "chunk_id": chunk.chunk_id,
                }
            ]
        },
        ensure_ascii=False,
    )
    judge = _CountingJudge(SupportVerdict.SUPPORTED)
    client, _, _ = _build_client(
        extractor_responses=[ner_json],
        explainer_responses=[explain_json],
        judge=judge,
        chunks=[chunk],
    )

    resp = client.post(
        "/analyze",
        json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"},
    )
    assert resp.status_code == 200
    result = Result.model_validate(resp.json())
    assert result.abstained is False
    assert result.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in result.red_flags
    assert result.disclaimer
    assert len(result.likely) == 1
    assert len(result.likely[0].claims) == 1
    claim = result.likely[0].claims[0]
    assert claim.citation.chunk_id == chunk.chunk_id
    assert claim.citation.source_id == "SRC:WHO_TB_2022"
    assert claim.citation.supported is True


def test_post_analyze_abstain_preserves_red_flags_and_asks_follow_up() -> None:
    ner_json = json.dumps(
        {"entities": [{"text": "ho ra máu", "id": None, "type": "symptom", "negated": False}]},
        ensure_ascii=False,
    )
    judge = _CountingJudge(SupportVerdict.SUPPORTED)
    client, _, exp_client = _build_client(
        extractor_responses=[ner_json],
        explainer_responses=[],
        judge=judge,
        diseases=_sample_diseases(weak=True),
    )

    resp = client.post("/analyze", json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"})
    assert resp.status_code == 200
    result = Result.model_validate(resp.json())
    assert result.abstained is True
    assert result.likely == []
    assert result.follow_up_questions
    assert result.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in result.red_flags
    assert exp_client.call_count == 0


def test_post_analyze_ner_failure_uses_deterministic_fallback_and_keeps_red_flags() -> None:
    chunk = _sample_chunk()
    judge = _CountingJudge(SupportVerdict.SUPPORTED)
    # extractor_responses rỗng -> FakeLLMClient ném LLMError
    client, _, exp_client = _build_client(
        extractor_responses=[],
        explainer_responses=[],
        judge=judge,
        chunks=[chunk],
    )

    resp = client.post("/analyze", json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"})
    assert resp.status_code == 200
    result = Result.model_validate(resp.json())
    assert result.abstained is True
    assert result.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in result.red_flags
    assert result.likely == []
    assert "thiếu thực thể" in result.disclaimer.lower()
    assert chunk.text in result.disclaimer
    assert chunk.chunk_id in result.disclaimer
    assert exp_client.call_count == 0
    assert judge.calls == 0


def test_post_analyze_explainer_failure_uses_verbatim_chunk_fallback_without_llm_retry() -> None:
    chunk = _sample_chunk()
    ner_json = json.dumps(
        {"entities": [{"text": "ho ra máu", "id": None, "type": "symptom", "negated": False}]},
        ensure_ascii=False,
    )
    judge = _CountingJudge(SupportVerdict.SUPPORTED)
    # explainer_responses rỗng -> FakeLLMClient ném LLMError
    client, _, exp_client = _build_client(
        extractor_responses=[ner_json],
        explainer_responses=[],
        judge=judge,
        chunks=[chunk],
    )

    resp = client.post("/analyze", json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"})
    assert resp.status_code == 200
    result = Result.model_validate(resp.json())
    assert result.abstained is False
    assert result.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in result.red_flags
    assert len(result.likely) == 1
    assert len(result.likely[0].claims) == 1
    fallback_claim = result.likely[0].claims[0]
    # Đối chiếu nguyên văn với chunk gốc
    assert fallback_claim.text == chunk.text
    assert fallback_claim.citation.chunk_id == chunk.chunk_id
    assert fallback_claim.citation.source_id == chunk.source_id
    assert exp_client.call_count == 1
    assert judge.calls == 0


def test_post_analyze_judge_error_or_all_rejected_returns_insufficient_without_fallback() -> None:
    chunk = _sample_chunk()
    ner_json = json.dumps(
        {"entities": [{"text": "ho ra máu", "id": None, "type": "symptom", "negated": False}]},
        ensure_ascii=False,
    )
    explain_json = json.dumps(
        {
            "claims": [
                {
                    "text": "Nhận định chưa được kiểm chứng.",
                    "chunk_id": chunk.chunk_id,
                }
            ]
        },
        ensure_ascii=False,
    )

    # 1. Judge lỗi -> loại nhận định, trả 'không đủ căn cứ', KHÔNG khôi phục bằng mẫu dự phòng
    client_err, _, _ = _build_client(
        extractor_responses=[ner_json],
        explainer_responses=[explain_json],
        judge=_CountingJudge(raise_error=True),
        chunks=[chunk],
    )
    resp_err = client_err.post("/analyze", json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"})
    assert resp_err.status_code == 200
    res_err = Result.model_validate(resp_err.json())
    assert res_err.likely[0].claims == []
    assert "không đủ căn cứ" in res_err.disclaimer
    assert res_err.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in res_err.red_flags

    # 2. Validator loại hết (CONTRADICTED) -> trả 'không đủ căn cứ', KHÔNG khôi phục
    client_rej, _, _ = _build_client(
        extractor_responses=[ner_json],
        explainer_responses=[explain_json],
        judge=_CountingJudge(SupportVerdict.CONTRADICTED),
        chunks=[chunk],
    )
    resp_rej = client_rej.post("/analyze", json={"text": "Tôi bị ho ra máu", "as_of": "2024-06-01"})
    assert resp_rej.status_code == 200
    res_rej = Result.model_validate(resp_rej.json())
    assert res_rej.likely[0].claims == []
    assert "không đủ căn cứ" in res_rej.disclaimer
    assert res_rej.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in res_rej.red_flags
