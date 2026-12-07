"""Unit test cho quy tắc abstain và câu hỏi phân biệt từ kết quả ranking."""

import pytest

from medgraph.config.ranking import RankingSettings, load_ranking_settings
from medgraph.graph.ranking import build_result_from_ranking, rank_candidates_with_abstain
from medgraph.models.linking import LinkedMention
from medgraph.models.ranking import DiseaseEvidence, SymptomEvidence
from medgraph.models.schemas import Entity, EntityType, Provenance, Urgency

pytestmark = pytest.mark.unit


def _settings(**updates: float | int) -> RankingSettings:
    values: dict[str, float | int] = {
        "alpha": 1.0,
        "beta": 1.0,
        "gamma": 1.0,
        "decay": 0.7,
        "auto_extracted_confidence": 0.5,
        "missing_cardinal_penalty": 0.2,
        "negated_cardinal_penalty": 0.4,
        "tau_min": 0.1,
        "tau_low": 0.5,
        "delta": 0.15,
        "top_k": 5,
    }
    values.update(updates)
    return RankingSettings(**values)


def _symptom(
    sym_id: str,
    *,
    idf: float = 1.0,
    weight: float = 1.0,
    cardinal: bool = False,
    name_vi: str | None = None,
) -> SymptomEvidence:
    return SymptomEvidence(
        symptom_id=sym_id,
        idf=idf,
        is_cardinal=cardinal,
        weight=weight,
        confidence=1.0,
        provenance=Provenance.CURATED,
        source_id="SRC:HPO",
        name_vi=name_vi,
    )


def _mention(sym_id: str) -> LinkedMention:
    return LinkedMention(
        entity=Entity(text=sym_id, id=sym_id, type=EntityType.SYMPTOM, negated=False),
    )


def test_load_tau_low_and_delta_from_yaml() -> None:
    cfg = load_ranking_settings()
    assert cfg.tau_low == pytest.approx(0.5)
    assert cfg.delta == pytest.approx(0.15)


def test_single_weak_candidate_triggers_low_top1_despite_normalized_likelihood_1() -> None:
    # Điểm thô = 0.2 < tau_low (0.5), dù Candidate.likelihood chuẩn hóa vẫn bằng 1.0
    weak_disease = DiseaseEvidence(
        disease_id="ICD10:J06.9",
        name_vi="Nhiễm khuẩn hô hấp trên",
        danger_level=1,
        cant_miss=False,
        symptoms=(
            _symptom("HP:0012735", idf=0.2, weight=1.0, name_vi="ho"),
            _symptom("HP:0001945", idf=1.0, cardinal=False, name_vi="sốt nhẹ"),
        ),
    )
    ev = rank_candidates_with_abstain(
        [weak_disease], [_mention("HP:0012735")], _settings(tau_low=0.5)
    )

    assert len(ev.ranking.likely) == 1
    assert ev.ranking.likely[0].likelihood == pytest.approx(1.0)
    assert ev.top1_raw_score == pytest.approx(0.2)
    assert ev.abstained is True
    assert ev.abstain_reason == "low_top1_score"
    assert ev.follow_up_questions


def test_tau_low_boundary_exact_threshold_does_not_abstain_for_single_candidate() -> None:
    # Điểm thô = 0.5 == tau_low (0.5) và chỉ có 1 ứng viên -> không abstain
    disease = DiseaseEvidence(
        disease_id="ICD10:J20.9",
        name_vi="Viêm phế quản cấp",
        danger_level=1,
        cant_miss=False,
        symptoms=(_symptom("HP:0012735", idf=0.5, weight=1.0),),
    )
    ev = rank_candidates_with_abstain([disease], [_mention("HP:0012735")], _settings(tau_low=0.5))

    assert ev.top1_raw_score == pytest.approx(0.5)
    assert ev.abstained is False
    assert ev.abstain_reason is None
    assert ev.follow_up_questions == ()


def test_close_top2_below_delta_and_exact_delta_boundary() -> None:
    # top1 score = 1.0, top2 score = 0.90 -> margin = 0.10 < delta (0.15) -> abstain
    d1 = DiseaseEvidence(
        disease_id="ICD10:J18.9",
        name_vi="Viêm phổi",
        danger_level=3,
        cant_miss=True,
        symptoms=(
            _symptom("S1", idf=1.0, weight=1.0),
            _symptom("S_DIFF_1", idf=1.0, cardinal=False, name_vi="sốt cao rét run"),
        ),
    )
    d2_close = DiseaseEvidence(
        disease_id="ICD10:J20.9",
        name_vi="Viêm phế quản",
        danger_level=1,
        cant_miss=False,
        symptoms=(_symptom("S1", idf=0.90, weight=1.0),),
    )
    ev_close = rank_candidates_with_abstain(
        [d1, d2_close], [_mention("S1")], _settings(tau_low=0.5, delta=0.15)
    )

    assert ev_close.abstained is True
    assert ev_close.abstain_reason == "close_top2_margin"
    assert any("sốt cao rét run" in q for q in ev_close.follow_up_questions)

    # Bằng ngưỡng delta: top1 = 1.0, top2 = 0.85 -> margin = 0.15 == delta -> không abstain
    d2_exact = DiseaseEvidence(
        disease_id="ICD10:J20.9",
        name_vi="Viêm phế quản",
        danger_level=1,
        cant_miss=False,
        symptoms=(_symptom("S1", idf=0.85, weight=1.0),),
    )
    ev_exact = rank_candidates_with_abstain(
        [d1, d2_exact], [_mention("S1")], _settings(tau_low=0.5, delta=0.15)
    )

    assert ev_exact.abstained is False
    assert ev_exact.abstain_reason is None


def test_tied_top_two_candidates_trigger_abstain() -> None:
    d1 = DiseaseEvidence(
        disease_id="ICD10:A",
        name_vi="Bệnh A",
        danger_level=2,
        cant_miss=False,
        symptoms=(
            _symptom("S1", idf=1.0),
            _symptom("S_A", idf=1.0, cardinal=False, name_vi="đau ngực"),
        ),
    )
    d2 = DiseaseEvidence(
        disease_id="ICD10:B",
        name_vi="Bệnh B",
        danger_level=2,
        cant_miss=False,
        symptoms=(
            _symptom("S1", idf=1.0),
            _symptom("S_B", idf=1.0, cardinal=False, name_vi="khò khè"),
        ),
    )
    ev = rank_candidates_with_abstain(
        [d1, d2], [_mention("S1")], _settings(tau_low=0.5, delta=0.15)
    )

    assert ev.ranking.likely[0].likelihood == pytest.approx(1.0)
    assert ev.ranking.likely[1].likelihood == pytest.approx(1.0)
    assert ev.abstained is True
    assert ev.abstain_reason == "close_top2_margin"
    assert ev.follow_up_questions


def test_no_candidates_triggers_abstain_with_clarification() -> None:
    ev = rank_candidates_with_abstain([], [_mention("S1")], _settings())
    assert ev.ranking.likely == ()
    assert ev.abstained is True
    assert ev.abstain_reason == "no_candidates"
    assert len(ev.follow_up_questions) == 1


def test_abstained_result_hides_confident_ranking_and_preserves_red_flags() -> None:
    d1 = DiseaseEvidence(
        disease_id="ICD10:J18.9",
        name_vi="Viêm phổi",
        danger_level=3,
        cant_miss=True,
        symptoms=(_symptom("S1", idf=0.2),),
    )
    ev = rank_candidates_with_abstain([d1], [_mention("S1")], _settings(tau_low=0.5))
    assert ev.abstained is True

    result = build_result_from_ranking(
        ev,
        urgency=Urgency.EMERGENCY,
        red_flags=["Ho ra máu", "Giảm bão hòa oxy máu (SpO2 < 90%)"],
        disclaimer="Chỉ mang tính tham khảo.",
    )
    assert result.abstained is True
    assert result.likely == []
    assert result.follow_up_questions
    assert result.urgency == Urgency.EMERGENCY
    assert result.red_flags == ["Ho ra máu", "Giảm bão hòa oxy máu (SpO2 < 90%)"]
