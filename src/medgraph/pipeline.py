"""Điều phối pipeline GraphRAG P3 (An toàn -> NER/Link -> Rank/Abstain -> RAG -> Validator)."""

import logging
from collections.abc import Callable, Sequence
from datetime import date
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from medgraph.config.ranking import RankingSettings
from medgraph.graph.ranking import build_result_from_ranking, rank_candidates_with_abstain
from medgraph.llm.base import LLMError
from medgraph.models.extraction import ExtractionResult
from medgraph.models.linking import LinkedMention
from medgraph.models.rag import INSUFFICIENT_EVIDENCE_MESSAGE, ExplanationResult, RetrievedChunk
from medgraph.models.ranking import DiseaseEvidence
from medgraph.models.schemas import Candidate, Citation, Claim, Entity, EntityType, Result, Urgency
from medgraph.rag.validator import CitationValidator
from medgraph.rag.validity import is_chunk_valid
from medgraph.safety.guardrails import GuardrailEngine, InputGuardDecision
from medgraph.safety.red_flags import RedFlagEngine, SafetyAssessment, VitalMeasurement

logger = logging.getLogger(__name__)

BASE_DISCLAIMER = (
    "Thông tin từ MedGraph chỉ mang tính tham khảo và giáo dục, không thay thế "
    "chẩn đoán hay chỉ định điều trị của bác sĩ."
)


class ExtractorProtocol(Protocol):
    """Giao diện trích thực thể từ văn bản."""

    def extract(self, text: str) -> ExtractionResult: ...


class LinkerProtocol(Protocol):
    """Giao diện liên kết thực thể sang mã chuẩn hóa."""

    def link(self, entity: Entity) -> LinkedMention: ...


class RetrieverProtocol(Protocol):
    """Giao diện truy xuất bằng chứng còn hiệu lực."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        as_of: date | None = None,
        source_ids: Sequence[str] | None = None,
    ) -> Sequence[RetrievedChunk]: ...


class ExplainerProtocol(Protocol):
    """Giao diện sinh nhận định từ bằng chứng."""

    def explain(
        self,
        candidate: Candidate,
        symptoms: Sequence[Entity],
        evidence: Sequence[RetrievedChunk],
    ) -> ExplanationResult: ...


class AnalyzeInput(BaseModel):
    """Dữ liệu đầu vào cho pipeline phân tích triệu chứng."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, description="Mô tả triệu chứng tiếng Việt")
    vitals: tuple[VitalMeasurement, ...] = ()
    risk_groups: tuple[str, ...] = ()
    as_of: date | None = Field(default=None, description="Ngày kiểm tra hiệu lực nguồn")

    @field_validator("text")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Nội dung phân tích không được để trống")
        return value


_URGENCY_ORDER: dict[Urgency, int] = {
    Urgency.SELF_CARE_INFO: 0,
    Urgency.MONITOR: 1,
    Urgency.SEE_DOCTOR_SOON: 2,
    Urgency.EMERGENCY: 3,
}


def _higher_urgency(base: Urgency, extra: Urgency) -> Urgency:
    return extra if _URGENCY_ORDER[extra] > _URGENCY_ORDER[base] else base


def _merge_safety(base: SafetyAssessment, extra: SafetyAssessment) -> SafetyAssessment:
    urgency = _higher_urgency(base.urgency, extra.urgency)
    merged_flags = tuple(dict.fromkeys([*base.red_flags, *extra.red_flags]))
    merged_rules = tuple(dict.fromkeys([*base.triggered_rule_ids, *extra.triggered_rule_ids]))
    merged_mods = tuple(dict.fromkeys([*base.applied_modifiers, *extra.applied_modifiers]))
    merged_sources = tuple(dict.fromkeys([*base.source_ids, *extra.source_ids]))
    return SafetyAssessment(
        urgency=urgency,
        red_flags=merged_flags,
        triggered_rule_ids=merged_rules,
        applied_modifiers=merged_mods,
        source_ids=merged_sources,
    )


def _verbatim_fallback_claims(
    retrieved: Sequence[RetrievedChunk],
    *,
    as_of: date | None,
) -> list[Claim]:
    """Dựng trích nguyên văn xác định từ các chunk gốc còn hiệu lực (không gọi LLM)."""
    claims: list[Claim] = []
    for item in retrieved:
        chunk = item.chunk
        if not is_chunk_valid(chunk, as_of=as_of):
            continue
        claims.append(
            Claim(
                text=chunk.text,
                citation=Citation(
                    chunk_id=chunk.chunk_id,
                    source_id=chunk.source_id,
                    supported=True,
                ),
            )
        )
    return claims


class MedGraphPipeline:
    """Pipeline điều phối toàn trình an toàn, linking, ranking, RAG và validator."""

    def __init__(
        self,
        *,
        red_flag_engine: RedFlagEngine,
        extractor: ExtractorProtocol,
        linker: LinkerProtocol,
        evidence_provider: Callable[[], Sequence[DiseaseEvidence]],
        ranking_settings: RankingSettings,
        retriever: RetrieverProtocol,
        explainer: ExplainerProtocol,
        validator: CitationValidator,
        guardrail_engine: GuardrailEngine | None = None,
        top_evidence_k: int = 3,
        max_explained_candidates: int = 3,
    ) -> None:
        self._red_flag_engine = red_flag_engine
        self._extractor = extractor
        self._linker = linker
        self._evidence_provider = evidence_provider
        self._ranking_settings = ranking_settings
        self._retriever = retriever
        self._explainer = explainer
        self._validator = validator
        self._guardrail_engine = guardrail_engine
        self._top_evidence_k = top_evidence_k
        self._max_explained_candidates = max_explained_candidates

    def _finalize_result(self, result: Result, guard: InputGuardDecision | None) -> Result:
        finalized = result
        if guard is not None and guard.notices:
            urgency = _higher_urgency(finalized.urgency, guard.min_urgency)
            disclaimer = finalized.disclaimer
            for notice in guard.notices:
                if notice not in disclaimer:
                    disclaimer = f"{disclaimer} {notice}".strip()
            finalized = finalized.model_copy(update={"urgency": urgency, "disclaimer": disclaimer})
        if self._guardrail_engine is not None:
            finalized = self._guardrail_engine.filter_output(finalized)
        return finalized

    def analyze(self, payload: AnalyzeInput) -> Result:
        """Chạy phân tích đầy đủ, bảo đảm trả Result và cảnh báo trong mọi nhánh."""
        # 1. Luật an toàn chạy trước tiên, độc lập hoàn toàn với NER/LLM
        safety = self._red_flag_engine.evaluate(
            text=payload.text,
            vitals=payload.vitals,
            risk_groups=payload.risk_groups,
        )

        # 1b. Guardrails đầu vào xác định (từ chối/chuyển hướng không gọi LLM)
        guard: InputGuardDecision | None = None
        if self._guardrail_engine is not None:
            guard = self._guardrail_engine.evaluate_input(payload.text)
            if guard.blocked:
                blocked_result = Result(
                    abstained=True,
                    urgency=_higher_urgency(safety.urgency, guard.min_urgency),
                    red_flags=list(safety.red_flags),
                    entities=[],
                    likely=[],
                    cant_miss=[],
                    follow_up_questions=[],
                    disclaimer=BASE_DISCLAIMER,
                )
                return self._finalize_result(blocked_result, guard)

        # 2. Trích thực thể (NER) — nếu LLM lỗi, chuyển sang mẫu dự phòng xác định
        try:
            extraction = self._extractor.extract(payload.text)
        except LLMError as exc:
            logger.warning("Extractor LLM lỗi, dùng mẫu dự phòng xác định: %s", exc)
            return self._finalize_result(self._build_ner_failure_fallback(payload, safety), guard)

        entities = list(extraction.entities)
        entity_safety = self._red_flag_engine.evaluate(
            text=payload.text,
            vitals=payload.vitals,
            risk_groups=payload.risk_groups,
            entities=entities,
        )
        safety = _merge_safety(safety, entity_safety)

        # 3. Linking & câu hỏi làm rõ từ linker
        links = tuple(self._linker.link(entity) for entity in entities)
        linker_clarifications = [link.clarification for link in links if link.clarification]
        if linker_clarifications:
            return self._finalize_result(
                Result(
                    abstained=True,
                    urgency=safety.urgency,
                    red_flags=list(safety.red_flags),
                    entities=entities,
                    likely=[],
                    cant_miss=[],
                    follow_up_questions=linker_clarifications,
                    disclaimer=BASE_DISCLAIMER,
                ),
                guard,
            )

        # 4. Graph ranking & quyết định abstain (F-032)
        abstain_eval = rank_candidates_with_abstain(
            self._evidence_provider(),
            links,
            self._ranking_settings,
        )
        if abstain_eval.abstained:
            result = build_result_from_ranking(
                abstain_eval,
                urgency=safety.urgency,
                red_flags=safety.red_flags,
                disclaimer=BASE_DISCLAIMER,
            )
            return self._finalize_result(result.model_copy(update={"entities": entities}), guard)

        # 5. Retrieval + Explain + Two-layer Citation Validator (tối đa 3 ứng viên đầu)
        positive_entities = [e for e in entities if not e.negated]
        symptom_terms = " ".join(e.text for e in positive_entities if e.type == EntityType.SYMPTOM)

        updated_likely: list[Candidate] = []
        explainer_failed = False
        validator_rejected_all = False
        missing_sources_on_fallback = False

        for idx, candidate in enumerate(abstain_eval.ranking.likely):
            if idx >= self._max_explained_candidates:
                updated_likely.append(candidate.model_copy(update={"claims": []}))
                continue

            query = f"{candidate.name_vi} {symptom_terms}".strip()
            retrieved = list(
                self._retriever.retrieve(
                    query,
                    top_k=self._top_evidence_k,
                    as_of=payload.as_of,
                )
            )
            allowed_ids = {item.chunk.chunk_id for item in retrieved}

            try:
                exp_result = self._explainer.explain(candidate, positive_entities, retrieved)
            except LLMError as exc:
                logger.warning("Explainer LLM lỗi cho '%s': %s", candidate.disease_id, exc)
                explainer_failed = True
                fallback_claims = _verbatim_fallback_claims(retrieved, as_of=payload.as_of)
                if not fallback_claims:
                    missing_sources_on_fallback = True
                updated_likely.append(candidate.model_copy(update={"claims": fallback_claims}))
                continue

            if exp_result.status == "insufficient_evidence":
                validator_rejected_all = True
                updated_likely.append(candidate.model_copy(update={"claims": []}))
                continue

            outcome = self._validator.validate_claims(
                exp_result.claims,
                allowed_chunk_ids=allowed_ids,
                as_of=payload.as_of,
                candidate_rank=idx,
            )
            if outcome.status == "insufficient_evidence":
                validator_rejected_all = True
            updated_likely.append(candidate.model_copy(update={"claims": list(outcome.claims)}))

        disclaimer_parts = [BASE_DISCLAIMER]
        if explainer_failed:
            msg = (
                "Mẫu dự phòng: không gọi được LLM giải thích, hiển thị bảng ứng viên "
                "và trích đoạn nguồn nguyên văn còn hiệu lực."
            )
            if missing_sources_on_fallback:
                msg += " Chưa tìm thấy đoạn nguồn còn hiệu lực phù hợp."
            disclaimer_parts.append(msg)
        elif validator_rejected_all and not any(c.claims for c in updated_likely):
            disclaimer_parts.append(
                f"Lưu ý giải thích: {INSUFFICIENT_EVIDENCE_MESSAGE} "
                "để công bố nhận định đã kiểm chứng."
            )

        return self._finalize_result(
            Result(
                abstained=False,
                urgency=safety.urgency,
                red_flags=list(safety.red_flags),
                entities=entities,
                likely=updated_likely,
                cant_miss=list(abstain_eval.ranking.cant_miss),
                follow_up_questions=[],
                disclaimer=" ".join(disclaimer_parts),
            ),
            guard,
        )

    def _build_ner_failure_fallback(
        self,
        payload: AnalyzeInput,
        safety: SafetyAssessment,
    ) -> Result:
        """Mẫu dự phòng xác định khi bước NER gặp lỗi LLM (không gọi lại LLM)."""
        retrieved = list(
            self._retriever.retrieve(
                payload.text,
                top_k=self._top_evidence_k,
                as_of=payload.as_of,
            )
        )
        fallback_claims = _verbatim_fallback_claims(retrieved, as_of=payload.as_of)

        notes = [
            "Mẫu dự phòng: dịch vụ trích xuất LLM tạm thời gặp lỗi.",
            "Chưa đủ căn cứ xếp hạng ứng viên bệnh do thiếu thực thể đã liên kết.",
        ]
        if fallback_claims:
            notes.append(
                "Đoạn nguồn nguyên văn tham khảo: "
                + " | ".join(
                    f"[{c.citation.chunk_id} / {c.citation.source_id}] {c.text}"
                    for c in fallback_claims
                )
            )
        else:
            notes.append("Không tìm thấy đoạn nguồn còn hiệu lực phù hợp.")

        return Result(
            abstained=True,
            urgency=safety.urgency,
            red_flags=list(safety.red_flags),
            entities=[],
            likely=[],
            cant_miss=[],
            follow_up_questions=[],
            disclaimer=f"{BASE_DISCLAIMER} {' '.join(notes)}",
        )
