"""Bằng chứng đọc từ graph và kết quả ranking."""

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
