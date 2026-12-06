"""Unit test cho CitationValidator hai lớp và cache phán quyết (F-030)."""

import json
from datetime import date
from pathlib import Path

import pytest

from medgraph.llm.base import LLMError
from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.rag import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    DocumentChunk,
    SupportVerdict,
)
from medgraph.models.schemas import Candidate, Citation, Claim, Result, Urgency
from medgraph.rag.chunker import compute_chunk_id, compute_content_hash
from medgraph.rag.store import InMemoryChunkStore
from medgraph.rag.validator import (
    CitationValidator,
    InMemoryVerdictCache,
    LLMSupportJudge,
)


class FakeJudge:
    """Bộ đánh giá lớp 2 giả lập có đếm số lần gọi và phiên bản cấu hình được."""

    def __init__(
        self,
        verdicts: dict[tuple[str, str], SupportVerdict] | None = None,
        *,
        version: str = "fake-judge:v1",
        raise_on_claim: str | None = None,
    ) -> None:
        self._verdicts = verdicts or {}
        self._version = version
        self._raise_on_claim = raise_on_claim
        self.calls: int = 0

    @property
    def evaluator_version(self) -> str:
        return self._version

    def judge(self, claim_text: str, evidence_text: str) -> SupportVerdict:
        self.calls += 1
        if self._raise_on_claim is not None and self._raise_on_claim in claim_text:
            raise LLMError("Lỗi bộ đánh giá")
        return self._verdicts.get((claim_text, evidence_text), SupportVerdict.INSUFFICIENT)


def _make_chunk(
    *,
    source_id: str = "SRC:BYT_COPD_2023",
    section: str = "Chẩn đoán",
    text: str = "Đo hô hấp ký FEV1/FVC dưới 0,70 sau test giãn phế quản.",
    status: str = "active",
    effective_from: date = date(2023, 7, 4),
    effective_to: date | None = None,
    superseded_by: str | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=compute_chunk_id(source_id, section, text),
        text=text,
        source_id=source_id,
        year=2023,
        section=section,
        section_path=(section,),
        chunk_index=0,
        effective_from=effective_from,
        effective_to=effective_to,
        status=status,
        superseded_by=superseded_by,
        content_hash=compute_content_hash(text),
    )


def _draft_claim(text: str, chunk_id: str) -> Claim:
    return Claim(text=text, citation=Citation(chunk_id=chunk_id, source_id=None, supported=None))


@pytest.mark.unit
def test_layer1_rejects_missing_out_of_turn_and_expired_without_calling_layer2() -> None:
    active_chunk = _make_chunk()
    other_candidate_chunk = _make_chunk(
        section="Điều trị",
        text="Cai thuốc lá giúp làm chậm tiến triển bệnh.",
    )
    expired_chunk = _make_chunk(
        source_id="SRC:BYT_COPD_2018",
        section="Chẩn đoán cũ",
        text="Tiêu chuẩn cũ năm 2018.",
        status="superseded",
        effective_from=date(2018, 6, 25),
        effective_to=date(2023, 7, 3),
        superseded_by="SRC:BYT_COPD_2023",
    )
    store = InMemoryChunkStore([active_chunk, other_candidate_chunk, expired_chunk])
    judge = FakeJudge(
        {
            ("C1", other_candidate_chunk.text): SupportVerdict.SUPPORTED,
            ("C2", expired_chunk.text): SupportVerdict.SUPPORTED,
        }
    )
    validator = CitationValidator(store, judge)

    claims = [
        _draft_claim("C1", other_candidate_chunk.chunk_id),  # Không thuộc allowed_chunk_ids
        _draft_claim("C2", expired_chunk.chunk_id),  # Nguồn hết hiệu lực / superseded
        _draft_claim("C3", "SRC:BYT_COPD_2023::missing::0000"),  # Không có trong kho
    ]
    outcome = validator.validate_claims(
        claims,
        allowed_chunk_ids={active_chunk.chunk_id, expired_chunk.chunk_id},
        as_of=date(2024, 6, 1),
    )

    assert outcome.status == "insufficient_evidence"
    assert outcome.message == INSUFFICIENT_EVIDENCE_MESSAGE
    assert outcome.claims == ()
    assert outcome.rejected_count == 3
    assert judge.calls == 0


@pytest.mark.unit
def test_layer2_partial_valid_and_rejects_contradicted_insufficient_and_errors() -> None:
    chunk = _make_chunk()
    store = InMemoryChunkStore([chunk])
    judge = FakeJudge(
        {
            ("Nhận định đúng", chunk.text): SupportVerdict.SUPPORTED,
            ("Nhận định sai", chunk.text): SupportVerdict.CONTRADICTED,
            ("Nhận định thiếu căn cứ", chunk.text): SupportVerdict.INSUFFICIENT,
        },
        raise_on_claim="Nhận định lỗi",
    )
    validator = CitationValidator(store, judge)

    claims = [
        _draft_claim("Nhận định đúng", chunk.chunk_id),
        _draft_claim("Nhận định sai", chunk.chunk_id),
        _draft_claim("Nhận định thiếu căn cứ", chunk.chunk_id),
        _draft_claim("Nhận định lỗi", chunk.chunk_id),
    ]
    outcome = validator.validate_claims(
        claims,
        allowed_chunk_ids={chunk.chunk_id},
        as_of=date(2024, 6, 1),
    )

    assert outcome.status == "validated"
    assert outcome.rejected_count == 3
    assert len(outcome.claims) == 1
    verified = outcome.claims[0]
    assert verified.text == "Nhận định đúng"
    assert verified.citation.chunk_id == chunk.chunk_id
    assert verified.citation.source_id == "SRC:BYT_COPD_2023"
    assert verified.citation.supported is True


@pytest.mark.unit
def test_llm_support_judge_with_prompt_v1() -> None:
    chunk = _make_chunk()
    store = InMemoryChunkStore([chunk])
    template = PromptRegistry(Path("prompts")).get("judge", "v1")
    client = FakeLLMClient(
        [json.dumps({"verdict": "supported", "reason": "Khớp trực tiếp"}, ensure_ascii=False)]
    )
    judge = LLMSupportJudge(client, template)
    validator = CitationValidator(store, judge)

    outcome = validator.validate_claims(
        [_draft_claim("Đo hô hấp ký giúp xác nhận tắc nghẽn.", chunk.chunk_id)],
        allowed_chunk_ids={chunk.chunk_id},
        as_of=date(2024, 6, 1),
    )

    assert outcome.status == "validated"
    assert len(outcome.claims) == 1
    assert outcome.claims[0].citation.supported is True


@pytest.mark.unit
def test_verdict_cache_hits_and_invalidates_on_content_or_version_change() -> None:
    chunk_v1 = _make_chunk(text="Nội dung đoạn gốc phiên bản 1.")
    chunk_v2 = _make_chunk(text="Nội dung đoạn gốc phiên bản 2 đã sửa.")
    store = InMemoryChunkStore([chunk_v1, chunk_v2])
    cache = InMemoryVerdictCache()

    judge_v1 = FakeJudge(
        {
            ("Nhận định A", chunk_v1.text): SupportVerdict.SUPPORTED,
            ("Nhận định A", chunk_v2.text): SupportVerdict.SUPPORTED,
        },
        version="judge:v1",
    )
    validator_v1 = CitationValidator(store, judge_v1, cache=cache)

    # Lần 1: miss -> gọi judge_v1
    out1 = validator_v1.validate_claims(
        [_draft_claim("Nhận định A", chunk_v1.chunk_id)],
        allowed_chunk_ids={chunk_v1.chunk_id},
        as_of=date(2024, 6, 1),
    )
    assert out1.status == "validated"
    assert judge_v1.calls == 1

    # Lần 2 cùng claim, cùng đoạn, cùng version -> trúng cache
    out2 = validator_v1.validate_claims(
        [_draft_claim("Nhận định A", chunk_v1.chunk_id)],
        allowed_chunk_ids={chunk_v1.chunk_id},
        as_of=date(2024, 6, 1),
    )
    assert out2.status == "validated"
    assert judge_v1.calls == 1

    # Đổi nội dung đoạn (content_hash đổi) -> cache miss
    out3 = validator_v1.validate_claims(
        [_draft_claim("Nhận định A", chunk_v2.chunk_id)],
        allowed_chunk_ids={chunk_v2.chunk_id},
        as_of=date(2024, 6, 1),
    )
    assert out3.status == "validated"
    assert judge_v1.calls == 2

    # Đổi phiên bản bộ đánh giá -> cache miss
    judge_v2 = FakeJudge(
        {("Nhận định A", chunk_v1.text): SupportVerdict.SUPPORTED},
        version="judge:v2",
    )
    validator_v2 = CitationValidator(store, judge_v2, cache=cache)
    out4 = validator_v2.validate_claims(
        [_draft_claim("Nhận định A", chunk_v1.chunk_id)],
        allowed_chunk_ids={chunk_v1.chunk_id},
        as_of=date(2024, 6, 1),
    )
    assert out4.status == "validated"
    assert judge_v2.calls == 1


@pytest.mark.unit
def test_checks_only_top_3_candidates_and_hides_unchecked_claims() -> None:
    chunk = _make_chunk()
    store = InMemoryChunkStore([chunk])
    judge = FakeJudge({("Nhận định", chunk.text): SupportVerdict.SUPPORTED})
    validator = CitationValidator(store, judge, max_candidates=3)

    items = [
        (
            Candidate(
                disease_id=f"ICD10:J{10 + i}",
                name_vi=f"Bệnh {i}",
                likelihood=0.9 - i * 0.1,
                danger_level=2,
            ),
            [_draft_claim("Nhận định", chunk.chunk_id)],
            {chunk.chunk_id},
        )
        for i in range(4)
    ]

    results = validator.validate_candidates(items, as_of=date(2024, 6, 1))

    assert [outcome.status for _, outcome in results] == [
        "validated",
        "validated",
        "validated",
        "not_checked",
    ]
    assert len(results[2][0].claims) == 1
    # Ứng viên thứ 4 chưa kiểm không được xuất nhận định ra ngoài
    assert results[3][0].claims == []
    assert results[3][1].claims == ()


@pytest.mark.unit
def test_all_rejected_returns_insufficient_while_preserving_red_flags() -> None:
    chunk = _make_chunk()
    store = InMemoryChunkStore([chunk])
    judge = FakeJudge({("Suy đoán", chunk.text): SupportVerdict.INSUFFICIENT})
    validator = CitationValidator(store, judge)

    candidate = Candidate(
        disease_id="ICD10:J18.9",
        name_vi="Viêm phổi",
        likelihood=0.8,
        danger_level=3,
        cant_miss=True,
    )
    updated_candidate, outcome = validator.validate_candidates(
        [(candidate, [_draft_claim("Suy đoán", chunk.chunk_id)], {chunk.chunk_id})],
        as_of=date(2024, 6, 1),
    )[0]

    assert outcome.status == "insufficient_evidence"
    assert outcome.message == "không đủ căn cứ"
    assert updated_candidate.claims == []

    # Đầu ra tích hợp vẫn giữ nguyên cảnh báo red-flag và mức khẩn cấp
    integrated = Result(
        abstained=False,
        urgency=Urgency.EMERGENCY,
        red_flags=["SpO2 dưới 90%"],
        likely=[updated_candidate],
        cant_miss=[updated_candidate],
        follow_up_questions=[],
        disclaimer=f"Thông tin tham khảo ({outcome.message}).",
    )
    assert integrated.red_flags == ["SpO2 dưới 90%"]
    assert integrated.urgency == Urgency.EMERGENCY
    assert "không đủ căn cứ" in integrated.disclaimer
