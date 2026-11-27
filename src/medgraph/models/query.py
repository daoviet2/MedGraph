"""Value objects cho kết quả pipeline truy vấn và dữ liệu demo cố định."""

from pydantic import BaseModel, ConfigDict, Field

from medgraph.models.extraction import ExtractionResult
from medgraph.models.linking import CatalogEntry, LinkedMention
from medgraph.models.ranking import DiseaseEvidence, RankingResult


class QueryResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    extraction: ExtractionResult
    links: tuple[LinkedMention, ...]
    ranking: RankingResult
    clarifications: tuple[str, ...]
    notice: str = "Điểm xếp hạng tương đối từ dữ liệu tham khảo; không phải chẩn đoán."


class FixtureParent(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    child_id: str
    parent_id: str
    hops: int = Field(ge=1, le=2)


class FixtureVector(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str
    values: tuple[float, ...]


class QueryFixtureGraph(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entries: tuple[CatalogEntry, ...]
    parents: tuple[FixtureParent, ...]
    vectors: tuple[FixtureVector, ...]
    evidence: tuple[DiseaseEvidence, ...]


class QueryFixtureCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    extraction: ExtractionResult
    expected_ids: tuple[str | None, ...]
    expected_top: str | None
    expected_clarification: bool
