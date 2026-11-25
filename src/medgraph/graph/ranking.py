"""Xếp bệnh theo điểm tương đối và mức nguy hiểm đã ghi trong graph."""

from collections.abc import Sequence

from medgraph.config.ranking import RankingSettings
from medgraph.models.linking import LinkedMention
from medgraph.models.ranking import DiseaseEvidence, EvidenceValue, RankingResult
from medgraph.models.schemas import Candidate, EntityType, Provenance


def rank_candidates(
    evidence: Sequence[DiseaseEvidence],
    mentions: Sequence[LinkedMention],
    settings: RankingSettings,
) -> RankingResult:
    """Tính trên toàn bộ bệnh trước khi cắt top-k và lọc cant_miss."""
    positive_symptoms: dict[str, int] = {}
    negated_symptoms: set[str] = set()
    risks: set[str] = set()
    for mention in mentions:
        entity = mention.entity
        if entity.id is None:
            continue
        if entity.type == EntityType.RISK and not entity.negated:
            risks.add(entity.id)
        if entity.type != EntityType.SYMPTOM:
            continue
        linked = [(entity.id, 0), *((parent.id, parent.hops) for parent in mention.parents)]
        for symptom_id, hops in linked:
            if entity.negated:
                negated_symptoms.add(symptom_id)
            else:
                positive_symptoms[symptom_id] = min(hops, positive_symptoms.get(symptom_id, hops))
    for symptom_id in negated_symptoms:
        positive_symptoms.pop(symptom_id, None)

    scored: list[tuple[DiseaseEvidence, float, list[str], dict[Provenance, int]]] = []
    for disease in evidence:
        symptom_score = 0.0
        risk_score = 0.0
        missing = 0
        negated = 0
        matched: list[str] = []
        provenance: dict[Provenance, int] = {}
        for edge in disease.symptoms:
            if edge.symptom_id in positive_symptoms:
                symptom_score += (
                    edge.weight
                    * _confidence(edge, settings)
                    * edge.idf
                    * settings.decay ** positive_symptoms[edge.symptom_id]
                )
                matched.append(edge.symptom_id)
                provenance[edge.provenance] = provenance.get(edge.provenance, 0) + 1
            elif edge.is_cardinal and edge.symptom_id in negated_symptoms:
                negated += 1
            elif edge.is_cardinal:
                missing += 1
        for edge in disease.risks:
            if edge.risk_id in risks:
                risk_score += edge.weight * _confidence(edge, settings)
                provenance[edge.provenance] = provenance.get(edge.provenance, 0) + 1
        score = (
            symptom_score
            + settings.alpha * risk_score
            - settings.beta * missing * settings.missing_cardinal_penalty
            - settings.gamma * negated * settings.negated_cardinal_penalty
        )
        scored.append((disease, score, matched, provenance))

    maximum = max((score for _, score, _, _ in scored), default=0.0)
    if maximum <= 0:
        return RankingResult(likely=(), cant_miss=())
    candidates = [
        Candidate(
            disease_id=disease.disease_id,
            name_vi=disease.name_vi,
            likelihood=max(0.0, score) / maximum,
            danger_level=disease.danger_level,
            cant_miss=disease.cant_miss,
            matched_symptoms=matched,
            provenance_mix=provenance,
        )
        for disease, score, matched, provenance in scored
    ]
    candidates.sort(key=lambda candidate: (-candidate.likelihood, candidate.disease_id))
    return RankingResult(
        likely=tuple(candidates[: settings.top_k]),
        cant_miss=tuple(
            candidate
            for candidate in candidates
            if candidate.cant_miss and candidate.likelihood >= settings.tau_min
        ),
    )


def _confidence(edge: EvidenceValue, settings: RankingSettings) -> float:
    provenance_factor = (
        settings.auto_extracted_confidence if edge.provenance == Provenance.AUTO_EXTRACTED else 1.0
    )
    return edge.confidence * provenance_factor
