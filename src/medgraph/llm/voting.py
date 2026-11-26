"""Đối chiếu hai LLM trên cùng ứng viên, chỉ giữ giao hợp lệ làm nháp."""

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from medgraph.llm.base import LLMClient, LLMError
from medgraph.llm.prompts import PromptTemplate
from medgraph.models.aliases import AliasDraftBatch, AliasEntity, normalize_alias
from medgraph.models.voting import (
    EdgeProposal,
    EdgeProposalBatch,
    VotedAlias,
    VotedEdge,
    VoteReport,
)


class VoteError(ValueError):
    """Đầu vào voting không hợp lệ."""


def read_edge_candidates(seed_dir: Path, *, limit: int | None = None) -> tuple[EdgeProposal, ...]:
    """Đọc cạnh seed có hướng và nguồn đã khai báo, dùng làm ứng viên voting."""
    if limit is not None and limit < 1:
        raise VoteError("limit must be positive")
    with (seed_dir / "sources.csv").open(newline="", encoding="utf-8") as stream:
        source_ids = {row["id"] for row in csv.DictReader(stream)}
    columns = {
        "indicates": ("symptom_id", "disease_id"),
        "has_risk_factor": ("disease_id", "risk_id"),
        "confirmed_by": ("disease_id", "lab_id"),
        "is_a": ("child_id", "parent_id"),
        "differential_of": ("disease_id", "other_id"),
        "documented_in": ("disease_id", "source_doc_id"),
    }
    selected: list[EdgeProposal] = []
    for relationship, (from_column, to_column) in columns.items():
        with (seed_dir / "edges" / f"{relationship}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            for row in csv.DictReader(stream):
                if row["source_id"] not in source_ids:
                    raise VoteError(f"Unknown edge source_id: {row['source_id']}")
                selected.append(
                    EdgeProposal(
                        relationship=relationship.upper(),
                        from_id=row[from_column],
                        to_id=row[to_column],
                        source_id=row["source_id"],
                    )
                )
                if limit is not None and len(selected) >= limit:
                    return tuple(selected)
    return tuple(selected)


def read_edge_context(
    seed_dir: Path, edges: Sequence[EdgeProposal]
) -> dict[tuple[str, str, str, str], str]:
    """Gắn tên và ghi chú seed vào prompt để model có ngữ cảnh kiểm tra."""
    names: dict[str, str] = {}
    for filename in ("symptoms.csv", "diseases.csv", "risk_factors.csv", "lab_tests.csv"):
        with (seed_dir / filename).open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                names[row["id"]] = row.get("name_vi") or row.get("name_en") or row["id"]
    with (seed_dir / "sources.csv").open(newline="", encoding="utf-8") as stream:
        titles = {row["id"]: row["title"] for row in csv.DictReader(stream)}
    wanted = {_edge_key(edge) for edge in edges}
    columns = {
        "indicates": ("symptom_id", "disease_id"),
        "has_risk_factor": ("disease_id", "risk_id"),
        "confirmed_by": ("disease_id", "lab_id"),
        "is_a": ("child_id", "parent_id"),
        "differential_of": ("disease_id", "other_id"),
        "documented_in": ("disease_id", "source_doc_id"),
    }
    context: dict[tuple[str, str, str, str], str] = {}
    for relationship, (left, right) in columns.items():
        with (seed_dir / "edges" / f"{relationship}.csv").open(
            newline="", encoding="utf-8"
        ) as stream:
            for row in csv.DictReader(stream):
                key = (relationship.upper(), row[left], row[right], row["source_id"])
                if key in wanted:
                    context[key] = json.dumps(
                        {
                            "from_name": names.get(row[left], row[left]),
                            "to_name": names.get(row[right], row[right]),
                            "source_title": titles[row["source_id"]],
                            "seed_note": row.get("notes", ""),
                        },
                        ensure_ascii=False,
                    )
    return context


def _edge_key(edge: EdgeProposal) -> tuple[str, str, str, str]:
    return edge.relationship, edge.from_id, edge.to_id, edge.source_id


class DraftVoter:
    """Hai client độc lập nhận cùng prompt và chỉ chấp nhận giao hợp lệ."""

    def __init__(
        self,
        client_a: LLMClient,
        client_b: LLMClient,
        alias_prompt: PromptTemplate,
        edge_prompt: PromptTemplate,
    ) -> None:
        self._clients = (client_a, client_b)
        self._prompts = (alias_prompt, edge_prompt)
        names = (
            client_a.model_for_tier(alias_prompt.model_tier),
            client_b.model_for_tier(alias_prompt.model_tier),
        )
        if names[0] == names[1]:
            raise VoteError("Voting requires two distinct model IDs")
        if alias_prompt.output_schema != "AliasDraftBatch":
            raise VoteError("Alias prompt schema mismatch")
        if edge_prompt.output_schema != "EdgeProposalBatch":
            raise VoteError("Edge prompt schema mismatch")
        self._names = names

    def vote(
        self,
        entities: Sequence[AliasEntity],
        edges: Sequence[EdgeProposal],
        source_ids: set[str],
        edge_context: Mapping[tuple[str, str, str, str], str] | None = None,
    ) -> tuple[tuple[VotedAlias, ...], tuple[VotedEdge, ...], VoteReport]:
        """Nguồn và cạnh phải thuộc input; lỗi một model cho tập đồng thuận rỗng."""
        by_id = {entity.entity_id: entity for entity in entities}
        if len(by_id) != len(entities):
            raise VoteError("Duplicate entity ID")
        if any(entity.source_id not in source_ids for entity in entities):
            raise VoteError("Entity has unknown source ID")
        allowed_edges = {_edge_key(edge) for edge in edges}
        if len(allowed_edges) != len(edges):
            raise VoteError("Duplicate edge candidate")
        if any(edge.source_id not in source_ids for edge in edges):
            raise VoteError("Edge has unknown source ID")

        alias_prompt, edge_prompt = self._prompts
        alias_text = alias_prompt.render(
            entities_json=json.dumps(
                [entity.model_dump() for entity in entities], ensure_ascii=False
            ),
            output_schema_json=json.dumps(AliasDraftBatch.model_json_schema(), ensure_ascii=False),
        )
        edge_text = edge_prompt.render(
            edges_json=json.dumps(
                [
                    {**edge.model_dump(), "context": (edge_context or {}).get(_edge_key(edge), "")}
                    for edge in edges
                ],
                ensure_ascii=False,
            ),
            output_schema_json=json.dumps(
                EdgeProposalBatch.model_json_schema(), ensure_ascii=False
            ),
        )
        aliases: list[AliasDraftBatch | None] = []
        proposals: list[EdgeProposalBatch | None] = []
        errors: list[str] = []
        for name, client in zip(self._names, self._clients, strict=True):
            try:
                aliases.append(
                    client.complete_structured(
                        alias_text,
                        AliasDraftBatch,
                        model_tier=alias_prompt.model_tier,
                        temperature=0.0,
                        prompt_name=alias_prompt.name,
                        prompt_version=alias_prompt.version,
                    )
                )
            except LLMError as exc:
                aliases.append(None)
                errors.append(f"{name}: alias: {exc}")
            try:
                proposals.append(
                    client.complete_structured(
                        edge_text,
                        EdgeProposalBatch,
                        model_tier=edge_prompt.model_tier,
                        temperature=0.0,
                        prompt_name=edge_prompt.name,
                        prompt_version=edge_prompt.version,
                    )
                )
            except LLMError as exc:
                proposals.append(None)
                errors.append(f"{name}: edge: {exc}")

        invalid: list[str] = []
        alias_maps: list[dict[tuple[str, str], str]] = []
        edge_sets: list[set[tuple[str, str, str, str]]] = []
        for name, batch, edge_batch in zip(self._names, aliases, proposals, strict=True):
            alias_map: dict[tuple[str, str], str] = {}
            for item in batch.aliases if batch is not None else ():
                entity = by_id.get(item.entity_id)
                norm = normalize_alias(item.alias)
                if entity is None or not norm:
                    invalid.append(f"{name}: alias: {item.entity_id}/{item.alias}")
                    continue
                known = {
                    normalize_alias(value) for value in (entity.name_vi, *entity.existing_aliases)
                }
                if norm in known:
                    continue
                alias_map.setdefault((item.entity_id, norm), item.alias)
            alias_maps.append(alias_map)
            edge_set: set[tuple[str, str, str, str]] = set()
            for item in edge_batch.edges if edge_batch is not None else ():
                key = _edge_key(item)
                if key not in allowed_edges:
                    invalid.append(f"{name}: edge: {'/'.join(key)}")
                    continue
                edge_set.add(key)
            edge_sets.append(edge_set)

        alias_agreement = set(alias_maps[0]) & set(alias_maps[1])
        edge_agreement = edge_sets[0] & edge_sets[1]
        voted_aliases = tuple(
            VotedAlias(
                entity_id=entity_id,
                entity_type=by_id[entity_id].entity_type,
                alias=alias_maps[0][(entity_id, norm)],
                alias_norm=norm,
                source_id=by_id[entity_id].source_id,
                model_a=self._names[0],
                model_b=self._names[1],
                prompt_version=alias_prompt.version,
            )
            for entity_id, norm in sorted(alias_agreement)
        )
        voted_edges = tuple(
            VotedEdge(
                relationship=relationship,
                from_id=from_id,
                to_id=to_id,
                source_id=source_id,
                model_a=self._names[0],
                model_b=self._names[1],
                prompt_version=edge_prompt.version,
            )
            for relationship, from_id, to_id, source_id in sorted(edge_agreement)
        )
        report = VoteReport(
            model_a=self._names[0],
            model_b=self._names[1],
            alias_proposals_a=len(aliases[0].aliases) if aliases[0] else 0,
            alias_proposals_b=len(aliases[1].aliases) if aliases[1] else 0,
            edge_proposals_a=len(proposals[0].edges) if proposals[0] else 0,
            edge_proposals_b=len(proposals[1].edges) if proposals[1] else 0,
            alias_consensus=len(voted_aliases),
            edge_consensus=len(voted_edges),
            alias_disagreements=tuple(
                f"{a}/{b}" for a, b in sorted(set(alias_maps[0]) ^ set(alias_maps[1]))
            ),
            edge_disagreements=tuple("/".join(key) for key in sorted(edge_sets[0] ^ edge_sets[1])),
            invalid_proposals=tuple(sorted(invalid)),
            errors=tuple(errors),
        )
        return voted_aliases, voted_edges, report


def write_vote_drafts(
    output_dir: Path,
    aliases: Sequence[VotedAlias],
    edges: Sequence[VotedEdge],
    report: VoteReport,
) -> None:
    """Ghi lại ba file nháp riêng; cùng input tạo cùng bytes, không sửa seed."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "aliases_draft.json": [item.model_dump() for item in aliases],
        "edges_draft.json": [item.model_dump() for item in edges],
        "vote_report.json": report.model_dump(),
    }
    for name, data in artifacts.items():
        path = output_dir / name
        payload = json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
