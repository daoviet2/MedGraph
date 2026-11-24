"""Tính chỉ số recall linker theo nhãn ID trực tiếp và ID cha."""

from pydantic import BaseModel, ConfigDict, Field

from medgraph.models.linking import LinkedMention
from medgraph.models.schemas import EntityType


class LinkingCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1)
    type: EntityType
    gold_id: str | None
    parent_id: str | None = None


class LinkingMetrics(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    correct: int
    total: int
    recall_at_k: float
    out_of_catalogue_asked: int
    out_of_catalogue_total: int
    parent_covered: int
    parent_total: int


def score_linking(cases: list[LinkingCase], outputs: list[LinkedMention], k: int) -> LinkingMetrics:
    if k != 1:
        raise ValueError("Current linker returns one candidate; use k=1")
    if len(cases) != len(outputs):
        raise ValueError("Case and output counts differ")
    positives = [
        (case, output)
        for case, output in zip(cases, outputs, strict=True)
        if case.gold_id is not None
    ]
    out_of_catalogue = [
        (case, output) for case, output in zip(cases, outputs, strict=True) if case.gold_id is None
    ]
    hierarchical = [(case, output) for case, output in positives if case.parent_id]
    correct = sum(output.entity.id == case.gold_id for case, output in positives)
    return LinkingMetrics(
        correct=correct,
        total=len(positives),
        recall_at_k=correct / len(positives) if positives else 0.0,
        out_of_catalogue_asked=sum(
            output.entity.id is None and output.clarification is not None
            for _, output in out_of_catalogue
        ),
        out_of_catalogue_total=len(out_of_catalogue),
        parent_covered=sum(
            any(parent.id == case.parent_id for parent in output.parents)
            for case, output in hierarchical
        ),
        parent_total=len(hierarchical),
    )
