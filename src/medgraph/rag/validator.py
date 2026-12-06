"""Kiểm chứng trích dẫn hai lớp (tồn tại/hiệu lực và mức ủng hộ) kèm cache phán quyết."""

import hashlib
import json
import logging
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from datetime import date
from typing import Protocol
from unicodedata import normalize

from medgraph.llm.base import LLMClient, LLMError
from medgraph.llm.prompts import PromptError, PromptTemplate
from medgraph.models.rag import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    JudgeVerdict,
    SupportVerdict,
    ValidationOutcome,
)
from medgraph.models.schemas import Candidate, Citation, Claim
from medgraph.rag.store import ChunkRepository
from medgraph.rag.validity import is_chunk_valid

logger = logging.getLogger(__name__)


class SupportJudge(Protocol):
    """Strategy đánh giá mức ủng hộ giữa nhận định và đoạn văn bản gốc."""

    @property
    def evaluator_version(self) -> str:
        """Định danh phiên bản bộ đánh giá dùng cho khóa cache."""
        ...

    def judge(self, claim_text: str, evidence_text: str) -> SupportVerdict:
        """Đánh giá xem ``evidence_text`` có ủng hộ ``claim_text`` hay không."""
        ...


class VerdictCache(Protocol):
    """Kho cache phán quyết theo (nhận định, phiên bản đoạn, phiên bản bộ đánh giá)."""

    def get(self, key: str) -> SupportVerdict | None: ...

    def put(self, key: str, verdict: SupportVerdict) -> None: ...


class InMemoryVerdictCache:
    """Cache phán quyết trong bộ nhớ."""

    def __init__(self) -> None:
        self._store: dict[str, SupportVerdict] = {}

    def get(self, key: str) -> SupportVerdict | None:
        return self._store.get(key)

    def put(self, key: str, verdict: SupportVerdict) -> None:
        self._store[key] = verdict


def compute_verdict_cache_key(
    *,
    claim_text: str,
    chunk_content_hash: str,
    evaluator_version: str,
) -> str:
    """Tính khóa cache bất biến theo nhận định, phiên bản đoạn và phiên bản bộ đánh giá."""
    claim_nfc = normalize("NFC", claim_text).strip()
    payload = f"{claim_nfc}\0{chunk_content_hash}\0{evaluator_version}"
    return hashlib.sha256(payload.encode()).hexdigest()


class LLMSupportJudge:
    """Adapter dùng LLMClient và prompt có version để đánh giá mức ủng hộ lớp 2."""

    def __init__(self, client: LLMClient, template: PromptTemplate) -> None:
        if template.output_schema != JudgeVerdict.__name__:
            raise PromptError("Judge prompt must declare JudgeVerdict")
        self._client = client
        self._template = template
        self._model_id = client.model_for_tier(template.model_tier)

    @property
    def evaluator_version(self) -> str:
        return f"{self._template.name}:{self._template.version}:{self._model_id}"

    def judge(self, claim_text: str, evidence_text: str) -> SupportVerdict:
        prompt = self._template.render(
            claim_json=json.dumps(normalize("NFC", claim_text), ensure_ascii=False),
            evidence_json=json.dumps(normalize("NFC", evidence_text), ensure_ascii=False),
        )
        result = self._client.complete_structured(
            prompt,
            JudgeVerdict,
            model_tier=self._template.model_tier,
            temperature=0.0,
            prompt_name=self._template.name,
            prompt_version=self._template.version,
        )
        return result.verdict


class CitationValidator:
    """Kiểm chứng trích dẫn hai lớp cho tối đa 3 ứng viên đầu."""

    def __init__(
        self,
        store: ChunkRepository,
        judge: SupportJudge,
        *,
        cache: VerdictCache | None = None,
        max_candidates: int = 3,
    ) -> None:
        if max_candidates <= 0:
            raise ValueError("max_candidates phải > 0")
        self.store = store
        self.judge = judge
        self.cache = cache if cache is not None else InMemoryVerdictCache()
        self.max_candidates = max_candidates

    def validate_claims(
        self,
        claims: Sequence[Claim],
        *,
        allowed_chunk_ids: AbstractSet[str],
        as_of: date | None = None,
        candidate_rank: int = 0,
    ) -> ValidationOutcome:
        """Kiểm chứng danh sách nhận định cho một ứng viên ở vị trí ``candidate_rank``."""
        if candidate_rank >= self.max_candidates:
            # Nhận định chưa kiểm cho ứng viên ngoài top-3 không được xuất ra
            return ValidationOutcome(
                claims=(),
                rejected_count=len(claims),
                status="not_checked",
            )

        valid_claims: list[Claim] = []
        rejected_count = 0

        for claim in claims:
            chunk_id = claim.citation.chunk_id

            # Lớp 1: thuộc evidence của đúng ứng viên, tra được trong kho, nguồn còn hiệu lực
            if chunk_id not in allowed_chunk_ids:
                rejected_count += 1
                continue

            chunk = self.store.get_by_id(chunk_id)
            if chunk is None or not is_chunk_valid(chunk, as_of=as_of):
                rejected_count += 1
                continue

            # Lớp 2: kiểm tra mức ủng hộ (ưu tiên tra cache theo claim + content_hash + version)
            cache_key = compute_verdict_cache_key(
                claim_text=claim.text,
                chunk_content_hash=chunk.content_hash,
                evaluator_version=self.judge.evaluator_version,
            )
            verdict = self.cache.get(cache_key)
            if verdict is None:
                try:
                    verdict = self.judge.judge(claim.text, chunk.text)
                except (LLMError, ValueError, RuntimeError) as exc:
                    logger.warning("Lỗi đánh giá lớp 2 cho chunk '%s': %s", chunk_id, exc)
                    rejected_count += 1
                    continue
                self.cache.put(cache_key, verdict)

            if verdict != SupportVerdict.SUPPORTED:
                rejected_count += 1
                continue

            valid_claims.append(
                Claim(
                    text=claim.text,
                    citation=Citation(
                        chunk_id=chunk.chunk_id,
                        source_id=chunk.source_id,
                        supported=True,
                    ),
                )
            )

        if not valid_claims:
            return ValidationOutcome(
                claims=(),
                rejected_count=rejected_count,
                status="insufficient_evidence",
                message=INSUFFICIENT_EVIDENCE_MESSAGE,
            )

        return ValidationOutcome(
            claims=tuple(valid_claims),
            rejected_count=rejected_count,
            status="validated",
        )

    def validate_candidates(
        self,
        items: Sequence[tuple[Candidate, Sequence[Claim], AbstractSet[str]]],
        *,
        as_of: date | None = None,
    ) -> list[tuple[Candidate, ValidationOutcome]]:
        """Kiểm chứng theo thứ tự ứng viên; chỉ kiểm tối đa ``max_candidates`` ứng viên đầu."""
        results: list[tuple[Candidate, ValidationOutcome]] = []
        for idx, (candidate, claims, allowed_ids) in enumerate(items):
            outcome = self.validate_claims(
                claims,
                allowed_chunk_ids=allowed_ids,
                as_of=as_of,
                candidate_rank=idx,
            )
            updated_candidate = candidate.model_copy(update={"claims": list(outcome.claims)})
            results.append((updated_candidate, outcome))
        return results
