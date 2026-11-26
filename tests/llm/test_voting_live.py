"""Smoke test thủ công với hai FPT model ID khác nhau và mẫu nhỏ."""

import csv
import os
from pathlib import Path

import pytest

from medgraph.config.settings import get_settings
from medgraph.llm.alias_builder import read_entities
from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.providers.fpt import FPTDeepSeekClient
from medgraph.llm.voting import (
    DraftVoter,
    read_edge_candidates,
    read_edge_context,
    write_vote_drafts,
)

pytestmark = pytest.mark.llm


def test_two_models_vote_alias_and_edge() -> None:
    settings = get_settings()
    model_a = os.getenv("VOTE_MODEL_A")
    model_b = os.getenv("VOTE_MODEL_B")
    if settings.fpt_api_key is None or not model_a or not model_b:
        pytest.skip("Set FPT_API_KEY, VOTE_MODEL_A and VOTE_MODEL_B")
    assert model_a != model_b
    tuned = settings.model_copy(
        update={
            "llm_max_tokens": 2048,
            "llm_timeout_seconds": 120.0,
            "fpt_thinking": "disabled",
            "fpt_trust_env": False,
        }
    )
    registry = PromptRegistry(Path("prompts"))
    voter = DraftVoter(
        FPTDeepSeekClient(tuned.model_copy(update={"fpt_model": model_a})),
        FPTDeepSeekClient(tuned.model_copy(update={"fpt_model": model_b})),
        registry.get("vote_aliases", "v1"),
        registry.get("vote_edges", "v1"),
    )
    with (settings.seed_dir / "sources.csv").open(newline="", encoding="utf-8") as stream:
        source_ids = {row["id"] for row in csv.DictReader(stream)}
    candidate_edges = read_edge_candidates(settings.seed_dir, limit=2)
    aliases, edges, report = voter.vote(
        read_entities(settings.seed_dir, limit=2),
        candidate_edges,
        source_ids,
        read_edge_context(settings.seed_dir, candidate_edges),
    )
    assert not report.errors
    assert report.alias_proposals_a >= report.alias_consensus
    assert report.alias_proposals_b >= report.alias_consensus
    assert report.edge_proposals_a >= report.edge_consensus
    assert report.edge_proposals_b >= report.edge_consensus
    write_vote_drafts(Path("reports/voting_live"), aliases, edges, report)
    print(report.model_dump_json(indent=2))
