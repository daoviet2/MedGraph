"""Xếp bệnh theo điểm tương đối, mức nguy hiểm và quyết định abstain."""

from collections.abc import Sequence

from medgraph.config.ranking import RankingSettings
from medgraph.models.linking import LinkedMention
from medgraph.models.ranking import (
    AbstainEvaluation,
    AbstainReason,
    DiseaseEvidence,
    EvidenceValue,
    RankingResult,
)
from medgraph.models.schemas import Candidate, EntityType, Provenance, Result, Urgency

_DEFAULT_CLARIFICATION = (
    "Bạn có thể mô tả rõ hơn triệu chứng chính, thời gian kéo dài và mức độ khó thở hiện tại không?"
)
_EPSILON = 1e-12
_DEFAULT_CLARIFICATION = (
    "Bạn có thể mô tả rõ hơn triệu chứng chính, thời gian kéo dài và mức độ khó thở hiện tại không?"
)
_EPSILON = 1e-12


def evaluate_abstain(
    *,
    likely: Sequence[Candidate],
    top1_raw_score: float,
    settings: RankingSettings,
) -> tuple[bool, AbstainReason | None]:
    """Quyết định abstain theo hai thang điểm rõ ràng.

    - ``tau_low`` so với ``top1_raw_score`` (điểm thô trước khi chia ``maximum``),
      vì ``Candidate.likelihood`` đã chuẩn hóa luôn gán ``1.0`` cho top-1 dương.
    - ``delta`` so với hiệu ``likely[0].likelihood - likely[1].likelihood``
      trên thang chuẩn hóa ``[0, 1]`` khi có ít nhất 2 ứng viên.
    """
    if not likely:
        return True, "no_candidates"
    if top1_raw_score + _EPSILON < settings.tau_low:
        return True, "low_top1_score"
    if len(likely) >= 2:
        margin = likely[0].likelihood - likely[1].likelihood
        if margin + _EPSILON < settings.delta:
            return True, "close_top2_margin"
    return False, None


def _select_follow_up_questions(
    evidence: Sequence[DiseaseEvidence],
    top_candidates: Sequence[Candidate],
    asked_symptoms: set[str],
    *,
    max_questions: int = 3,
) -> tuple[str, ...]:
    """Chọn triệu chứng chưa hỏi có khả năng phân biệt tốt nhất giữa các ứng viên đầu."""
    if not top_candidates:
        return (_DEFAULT_CLARIFICATION,)

    evidence_by_id = {item.disease_id: item for item in evidence}
    top_ids = [cand.disease_id for cand in top_candidates[:3]]
    candidate_docs = [evidence_by_id[did] for did in top_ids if did in evidence_by_id]
    if not candidate_docs:
        return (_DEFAULT_CLARIFICATION,)

    symptom_stats: dict[str, tuple[int, bool, str]] = {}
    for doc in candidate_docs:
        seen_in_doc: set[str] = set()
        for sym in doc.symptoms:
            if sym.symptom_id in asked_symptoms or sym.symptom_id in seen_in_doc:
                continue
            seen_in_doc.add(sym.symptom_id)
            prev_count, prev_cardinal, prev_label = symptom_stats.get(
                sym.symptom_id, (0, False, sym.name_vi or sym.symptom_id)
            )
            symptom_stats[sym.symptom_id] = (
                prev_count + 1,
                prev_cardinal or sym.is_cardinal,
                sym.name_vi or prev_label,
            )

    if not symptom_stats:
        return (_DEFAULT_CLARIFICATION,)

    num_docs = len(candidate_docs)

    def _sort_key(item: tuple[str, tuple[int, bool, str]]) -> tuple[int, int, int, str]:
        sym_id, (count, is_cardinal, _) = item
        discriminative = 1 if 0 < count < num_docs else 0
        return (-discriminative, -(1 if is_cardinal else 0), -count, sym_id)

    ranked_symptoms = sorted(symptom_stats.items(), key=_sort_key)[:max_questions]
    return tuple(f"Bạn có biểu hiện {label} không?" for _, (_, _, label) in ranked_symptoms)


def rank_candidates_with_abstain(
    evidence: Sequence[DiseaseEvidence],
    mentions: Sequence[LinkedMention],
    settings: RankingSettings,
) -> AbstainEvaluation:
    """Xếp hạng toàn bộ bệnh, lưu điểm thô top-1 và đánh giá điều kiện abstain."""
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

    asked_symptoms = set(positive_symptoms.keys()) | negated_symptoms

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
        return AbstainEvaluation(
            ranking=RankingResult(likely=(), cant_miss=()),
            top1_raw_score=maximum,
            abstained=True,
            abstain_reason="no_candidates",
            follow_up_questions=(_DEFAULT_CLARIFICATION,),
        )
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
    likely = tuple(candidates[: settings.top_k])
    cant_miss = tuple(
        candidate
        for candidate in candidates
        if candidate.cant_miss and candidate.likelihood >= settings.tau_min
    )
    ranking = RankingResult(likely=likely, cant_miss=cant_miss)

    abstained, abstain_reason = evaluate_abstain(
        likely=likely,
        top1_raw_score=maximum,
        settings=settings,
    )
    follow_ups = _select_follow_up_questions(evidence, likely, asked_symptoms) if abstained else ()
    abstained, abstain_reason = evaluate_abstain(
        likely=likely,
        top1_raw_score=maximum,
        settings=settings,
    )
    follow_ups = _select_follow_up_questions(evidence, likely, asked_symptoms) if abstained else ()

    return AbstainEvaluation(
        ranking=ranking,
        top1_raw_score=maximum,
        abstained=abstained,
        abstain_reason=abstain_reason,
        follow_up_questions=follow_ups,
    )


def rank_candidates(
    evidence: Sequence[DiseaseEvidence],
    mentions: Sequence[LinkedMention],
    settings: RankingSettings,
) -> RankingResult:
    """Tính trên toàn bộ bệnh trước khi cắt top-k và lọc cant_miss (giữ hợp đồng P2)."""
    return rank_candidates_with_abstain(evidence, mentions, settings).ranking


def build_result_from_ranking(
    evaluation: AbstainEvaluation,
    *,
    urgency: Urgency,
    red_flags: Sequence[str],
    disclaimer: str,
) -> Result:
    """Chuyển AbstainEvaluation sang Result; khi abstain ẩn thứ hạng tự tin nhưng giữ red-flag."""
    return Result(
        abstained=evaluation.abstained,
        urgency=urgency,
        red_flags=list(red_flags),
        likely=[] if evaluation.abstained else list(evaluation.ranking.likely),
        cant_miss=list(evaluation.ranking.cant_miss),
        follow_up_questions=list(evaluation.follow_up_questions),
        disclaimer=disclaimer,
    )


def _confidence(edge: EvidenceValue, settings: RankingSettings) -> float:
    provenance_factor = (
        settings.auto_extracted_confidence if edge.provenance == Provenance.AUTO_EXTRACTED else 1.0
    )
    return edge.confidence * provenance_factor
