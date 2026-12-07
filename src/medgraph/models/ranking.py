"""Bằng chứng đọc từ graph và kết quả ranking."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from medgraph.models.schemas import Candidate, Provenance


class EvidenceValue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    weight: float = Field(ge=0)
    provenance: Provenance
    confidence: float = Field(ge=0, le=1)
    source_id: str = Field(min_length=1)


class SymptomEvidence(EvidenceValue):
    symptom_id: str
    idf: float
    is_cardinal: bool
    name_vi: str | None = None


class RiskEvidence(EvidenceValue):
    risk_id: str


class DiseaseEvidence(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    disease_id: str
    name_vi: str
    danger_level: int = Field(ge=1, le=3)
    cant_miss: bool
    symptoms: tuple[SymptomEvidence, ...] = ()
    risks: tuple[RiskEvidence, ...] = ()


class RankingResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    likely: tuple[Candidate, ...]
    cant_miss: tuple[Candidate, ...]


AbstainReason = Literal["no_candidates", "low_top1_score", "close_top2_margin"]


class AbstainEvaluation(BaseModel):
    """Kết quả xếp hạng kèm tín hiệu độ mạnh top-1 và quyết định abstain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ranking: RankingResult
    top1_raw_score: float = 0.0
    abstained: bool = False
    abstain_reason: AbstainReason | None = None
    follow_up_questions: tuple[str, ...] = ()
