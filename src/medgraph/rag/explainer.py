"""Sinh nhận định tiếng Việt từ bằng chứng bằng prompt có phiên bản."""

import json
from collections.abc import Sequence
from unicodedata import normalize

from medgraph.llm.base import LLMClient
from medgraph.llm.prompts import PromptError, PromptTemplate
from medgraph.models.rag import (
    DocumentChunk,
    ExplanationDraftBatch,
    ExplanationResult,
    RetrievedChunk,
)
from medgraph.models.schemas import Candidate, Citation, Claim, Entity


def _to_document_chunk(item: RetrievedChunk | DocumentChunk) -> DocumentChunk:
    return item.chunk if isinstance(item, RetrievedChunk) else item


def _format_evidence_block(chunks: Sequence[DocumentChunk]) -> str:
    lines: list[str] = []
    for chunk in chunks:
        lines.append(
            f"[chunk_id={chunk.chunk_id} | section={chunk.section} | year={chunk.year}]\n"
            f"{normalize('NFC', chunk.text)}"
        )
    return "\n\n".join(lines)


class EvidenceExplainer:
    """Sinh danh sách Claim nháp (chưa kiểm chứng) từ evidence của một ứng viên."""

    def __init__(self, client: LLMClient, template: PromptTemplate) -> None:
        if template.output_schema != ExplanationDraftBatch.__name__:
            raise PromptError("Explanation prompt must declare ExplanationDraftBatch")
        self._client = client
        self._template = template

    def explain(
        self,
        candidate: Candidate,
        symptoms: Sequence[Entity],
        evidence: Sequence[RetrievedChunk | DocumentChunk],
    ) -> ExplanationResult:
        """Sinh nhận định từ evidence; tách evidence rỗng khỏi lỗi provider/JSON."""
        chunks = [_to_document_chunk(item) for item in evidence]
        if not chunks:
            return ExplanationResult(status="insufficient_evidence", claims=())

        candidate_payload = {
            "disease_id": candidate.disease_id,
            "name_vi": normalize("NFC", candidate.name_vi),
            "matched_symptoms": [normalize("NFC", s) for s in candidate.matched_symptoms],
        }
        symptoms_payload = [
            {
                "text": normalize("NFC", entity.text),
                "type": entity.type.value,
                "negated": entity.negated,
                "duration_days": entity.duration_days,
                "severity": entity.severity,
                "value": entity.value,
                "unit": entity.unit,
            }
            for entity in symptoms
        ]

        prompt = self._template.render(
            candidate_json=json.dumps(candidate_payload, ensure_ascii=False),
            symptoms_json=json.dumps(symptoms_payload, ensure_ascii=False),
            evidence_block=_format_evidence_block(chunks),
        )

        # Lỗi provider (LLMError) hoặc lỗi JSON/schema (LLMOutputError) được truyền ra cho caller
        batch = self._client.complete_structured(
            prompt,
            ExplanationDraftBatch,
            model_tier=self._template.model_tier,
            temperature=0.0,
            prompt_name=self._template.name,
            prompt_version=self._template.version,
        )

        # Model không tự quyết định source_id hay supported; Validator (F-030) sẽ kiểm chứng
        claims = tuple(
            Claim(
                text=draft.text,
                citation=Citation(
                    chunk_id=draft.chunk_id,
                    source_id=None,
                    supported=None,
                ),
            )
            for draft in batch.claims
        )
        return ExplanationResult(status="generated", claims=claims)
