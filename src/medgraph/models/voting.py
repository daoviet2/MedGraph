"""Hợp đồng dữ liệu cho voting offline và dấu vết rà soát."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class EdgeProposal(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    relationship: str = Field(min_length=1)
    from_id: str = Field(min_length=1)
    to_id: str = Field(min_length=1)
    source_id: str = Field(min_length=1)


class EdgeProposalBatch(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    edges: tuple[EdgeProposal, ...]


class VotedAlias(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_id: str
    entity_type: Literal["symptom", "disease"]
    alias: str
    alias_norm: str
    source_id: str
    model_a: str
    model_b: str
    prompt_version: str
    provenance: Literal["auto_extracted"] = "auto_extracted"
    review_status: Literal["pending"] = "pending"


class VotedEdge(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    relationship: str
    from_id: str
    to_id: str
    source_id: str
    model_a: str
    model_b: str
    prompt_version: str
    provenance: Literal["auto_extracted"] = "auto_extracted"
    review_status: Literal["pending"] = "pending"


class VoteReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_a: str
    model_b: str
    alias_proposals_a: int = Field(ge=0)
    alias_proposals_b: int = Field(ge=0)
    edge_proposals_a: int = Field(ge=0)
    edge_proposals_b: int = Field(ge=0)
    alias_consensus: int = Field(ge=0)
    edge_consensus: int = Field(ge=0)
    alias_disagreements: tuple[str, ...]
    edge_disagreements: tuple[str, ...]
    invalid_proposals: tuple[str, ...]
    errors: tuple[str, ...]
