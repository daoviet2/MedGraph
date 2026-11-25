"""F-024: kiểm tra từng thành phần điểm bằng ví dụ tính tay."""

import pytest

from medgraph.config.ranking import RankingSettings, load_ranking_settings
from medgraph.graph.ranking import rank_candidates
from medgraph.models.linking import LinkedMention, ParentLink
from medgraph.models.ranking import DiseaseEvidence, RiskEvidence, SymptomEvidence
from medgraph.models.schemas import Entity, EntityType, Provenance

pytestmark = pytest.mark.unit


def settings(**updates: float | int) -> RankingSettings:
    values = dict(
        alpha=2.0,
        beta=3.0,
        gamma=4.0,
        decay=0.5,
        auto_extracted_confidence=0.5,
        missing_cardinal_penalty=0.2,
        negated_cardinal_penalty=0.4,
        tau_min=0.1,
        top_k=5,
    )
    values.update(updates)
    return RankingSettings(**values)


def symptom(
    identifier: str, *, idf: float = 1.0, cardinal: bool = False, confidence: float = 1.0
) -> SymptomEvidence:
    return SymptomEvidence(
        symptom_id=identifier,
        idf=idf,
        is_cardinal=cardinal,
        weight=1,
        confidence=confidence,
        provenance=Provenance.CURATED,
        source_id="SRC:HPO",
    )


def mention(
    identifier: str, *, negated: bool = False, parents: tuple[ParentLink, ...] = ()
) -> LinkedMention:
    return LinkedMention(
        entity=Entity(text=identifier, id=identifier, type=EntityType.SYMPTOM, negated=negated),
        parents=parents,
    )


def test_score_components_and_no_double_penalty() -> None:
    disease = DiseaseEvidence(
        disease_id="ICD10:A",
        name_vi="Bệnh A",
        danger_level=2,
        cant_miss=False,
        symptoms=(
            symptom("direct", idf=2, confidence=0.8),
            symptom("parent", cardinal=True),
            symptom("missing", cardinal=True),
            symptom("negated", cardinal=True),
        ),
        risks=(
            RiskEvidence(
                risk_id="RF:r",
                weight=1,
                confidence=1,
                provenance=Provenance.AUTO_EXTRACTED,
                source_id="SRC:HPO",
            ),
        ),
    )
    other = DiseaseEvidence(
        disease_id="ICD10:B",
        name_vi="Bệnh B",
        danger_level=1,
        cant_miss=False,
        symptoms=(symptom("direct", idf=0.5),),
    )
    mentions = [
        mention(
            "direct",
            parents=(
                ParentLink(id="parent", hops=2, negated=False),
                ParentLink(id="parent", hops=1, negated=False),
            ),
        ),
        mention("negated", negated=True),
        LinkedMention(entity=Entity(text="risk", id="RF:r", type=EntityType.RISK)),
    ]
    result = rank_candidates([disease, other], mentions, settings())
    # A = 1*0.8*2 + 1*1*1*0.5 + 2*(1*0.5) - 3*0.2 - 4*0.4 = 0.9
    assert result.likely[0].disease_id == "ICD10:A"
    assert result.likely[0].likelihood == 1
    assert result.likely[1].likelihood == pytest.approx(0.5 / 0.9)
    assert result.likely[0].matched_symptoms == ["direct", "parent"]


def test_cant_miss_is_selected_before_top_five_cut() -> None:
    diseases = [
        DiseaseEvidence(
            disease_id=f"ICD10:{index}",
            name_vi=str(index),
            danger_level=3 if index == 6 else 1,
            cant_miss=index == 6,
            symptoms=(symptom("s", idf=7 - index),),
        )
        for index in range(1, 7)
    ]
    result = rank_candidates(diseases, [mention("s")], settings())
    assert len(result.likely) == 5
    assert result.cant_miss[0].disease_id == "ICD10:6"
    assert result.cant_miss[0].danger_level == 3


def test_empty_and_nonpositive_scores() -> None:
    disease = DiseaseEvidence(
        disease_id="ICD10:A",
        name_vi="A",
        danger_level=1,
        cant_miss=True,
        symptoms=(symptom("missing", cardinal=True),),
    )
    assert rank_candidates([], [], settings()).likely == ()
    assert rank_candidates([disease], [], settings()).likely == ()
    positive = DiseaseEvidence(
        disease_id="ICD10:B",
        name_vi="B",
        danger_level=1,
        cant_miss=False,
        symptoms=(symptom("present"),),
    )
    result = rank_candidates([disease, positive], [mention("present")], settings())
    assert next(item for item in result.likely if item.disease_id == "ICD10:A").likelihood == 0


def test_tie_order_and_config() -> None:
    diseases = [
        DiseaseEvidence(
            disease_id=identifier,
            name_vi=identifier,
            danger_level=1,
            cant_miss=False,
            symptoms=(symptom("s"),),
        )
        for identifier in ("ICD10:Z", "ICD10:A")
    ]
    assert [
        item.disease_id for item in rank_candidates(diseases, [mention("s")], settings()).likely
    ] == ["ICD10:A", "ICD10:Z"]
    assert load_ranking_settings().top_k == 5
