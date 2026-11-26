"""Voting offline: giao chuẩn hóa, nguồn hợp lệ, lỗi model và file nháp ổn định."""

import json
from pathlib import Path

import pytest

from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.llm.voting import DraftVoter, VoteError, write_vote_drafts
from medgraph.models.aliases import AliasEntity
from medgraph.models.voting import EdgeProposal

pytestmark = pytest.mark.unit


class NamedFake(FakeLLMClient):
    def __init__(self, name: str, responses: list[str]) -> None:
        super().__init__(responses)
        self._name = name

    def model_for_tier(self, model_tier: str) -> str:
        return self._name


def _voter(a: FakeLLMClient, b: FakeLLMClient) -> DraftVoter:
    registry = PromptRegistry(Path("prompts"))
    return DraftVoter(a, b, registry.get("vote_aliases", "v1"), registry.get("vote_edges", "v1"))


def _inputs() -> tuple[list[AliasEntity], list[EdgeProposal]]:
    return [
        AliasEntity(
            entity_id="HP:1",
            entity_type="symptom",
            name_vi="Khò khè",
            source_id="SRC:TEST",
            existing_aliases=(),
        )
    ], [
        EdgeProposal(
            relationship="INDICATES",
            from_id="HP:1",
            to_id="ICD:1",
            source_id="SRC:TEST",
        )
    ]


def _fixture() -> dict[str, object]:
    return json.loads(Path("tests/fixtures/voting/consensus.json").read_text(encoding="utf-8"))


def test_consensus_disagreement_and_idempotent_drafts(tmp_path: Path) -> None:
    fixture = _fixture()
    a = NamedFake("model-a", [json.dumps(fixture["alias_a"]), json.dumps(fixture["edge_a"])])
    b = NamedFake("model-b", [json.dumps(fixture["alias_b"]), json.dumps(fixture["edge_b"])])
    aliases, edges, report = _voter(a, b).vote(*_inputs(), {"SRC:TEST"})
    assert len(aliases) == len(edges) == 1
    assert aliases[0].alias_norm == "tho rit"
    assert aliases[0].review_status == edges[0].review_status == "pending"
    assert aliases[0].model_a == "model-a" and aliases[0].model_b == "model-b"
    assert len(report.alias_disagreements) == 2
    assert report.alias_proposals_a == report.alias_proposals_b == 2
    write_vote_drafts(tmp_path / "voting", aliases, edges, report)
    before = {path.name: path.read_bytes() for path in (tmp_path / "voting").iterdir()}
    write_vote_drafts(tmp_path / "voting", aliases, edges, report)
    assert before == {path.name: path.read_bytes() for path in (tmp_path / "voting").iterdir()}


def test_invalid_edge_source_and_direction_are_excluded() -> None:
    fixture = _fixture()
    invalid = {
        "edges": [
            {
                "relationship": "INDICATES",
                "from_id": "HP:1",
                "to_id": "ICD:1",
                "source_id": "SRC:BAD",
            },
            {
                "relationship": "INDICATES",
                "from_id": "ICD:1",
                "to_id": "HP:1",
                "source_id": "SRC:TEST",
            },
        ]
    }
    a = NamedFake("a", [json.dumps(fixture["alias_a"]), json.dumps(invalid)])
    b = NamedFake("b", [json.dumps(fixture["alias_b"]), json.dumps(fixture["edge_b"])])
    _, edges, report = _voter(a, b).vote(*_inputs(), {"SRC:TEST"})
    assert edges == ()
    assert len(report.invalid_proposals) == 2


def test_missing_seed_source_rejected_before_llm() -> None:
    a, b = NamedFake("a", []), NamedFake("b", [])
    with pytest.raises(VoteError, match="unknown source"):
        _voter(a, b).vote(*_inputs(), set())
    assert a.call_count == b.call_count == 0


def test_one_model_failure_yields_no_consensus() -> None:
    fixture = _fixture()
    a = NamedFake("a", [json.dumps(fixture["alias_a"]), json.dumps(fixture["edge_a"])])
    b = NamedFake("b", [])
    aliases, edges, report = _voter(a, b).vote(*_inputs(), {"SRC:TEST"})
    assert aliases == edges == ()
    assert len(report.errors) == 2


def test_same_model_id_rejected() -> None:
    with pytest.raises(VoteError, match="distinct"):
        _voter(NamedFake("same", []), NamedFake("same", []))
