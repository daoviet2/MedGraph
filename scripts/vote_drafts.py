"""CLI voting offline, chỉ ghi file nháp trong data/voting_drafts."""

import argparse
import csv
from pathlib import Path

from medgraph.config.settings import get_settings
from medgraph.llm.alias_builder import read_entities
from medgraph.llm.factory import create_llm_client
from medgraph.llm.prompts import PromptRegistry
from medgraph.llm.voting import (
    DraftVoter,
    read_edge_candidates,
    read_edge_context,
    write_vote_drafts,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vote alias and edge drafts with two models")
    parser.add_argument("--model-a", required=True, help="First FPT model ID")
    parser.add_argument("--model-b", required=True, help="Second FPT model ID")
    parser.add_argument("--limit", type=int, default=2, help="Candidate count per kind")
    parser.add_argument("--output-dir", type=Path, default=Path("data/voting_drafts"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.limit < 1 or args.model_a == args.model_b:
        parser.error("positive limit and two distinct model IDs are required")

    settings = get_settings()
    entities = read_entities(settings.seed_dir, limit=args.limit)
    edges = read_edge_candidates(settings.seed_dir, limit=args.limit)
    if args.dry_run:
        print(f"Candidates: {len(entities)} entities, {len(edges)} edges; no LLM calls")
        return
    if settings.llm_provider != "fpt":
        parser.error("live voting requires LLM_PROVIDER=fpt")
    registry = PromptRegistry(Path("prompts"))
    tuned = settings.model_copy(
        update={
            "llm_max_tokens": settings.alias_max_tokens,
            "llm_timeout_seconds": settings.alias_timeout_seconds,
            "fpt_thinking": "disabled",
        }
    )
    voter = DraftVoter(
        create_llm_client(tuned.model_copy(update={"fpt_model": args.model_a})),
        create_llm_client(tuned.model_copy(update={"fpt_model": args.model_b})),
        registry.get("vote_aliases", "v1"),
        registry.get("vote_edges", "v1"),
    )
    with (settings.seed_dir / "sources.csv").open(newline="", encoding="utf-8") as stream:
        sources = {row["id"] for row in csv.DictReader(stream)}
    aliases, voted_edges, report = voter.vote(
        entities, edges, sources, read_edge_context(settings.seed_dir, edges)
    )
    write_vote_drafts(args.output_dir, aliases, voted_edges, report)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
