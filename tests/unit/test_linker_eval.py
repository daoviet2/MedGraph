"""Đếm đúng ID, hỏi lại và độ phủ tổ tiên bằng fixture nhỏ."""

import pytest

from medgraph.models.linking import LinkedMention, ParentLink
from medgraph.models.schemas import Entity, EntityType
from medgraph.nlp.linker_eval import LinkingCase, score_linking

pytestmark = pytest.mark.unit


def test_metrics_keep_direct_id_and_parent_separate() -> None:
    cases = [
        LinkingCase(text="a", type=EntityType.SYMPTOM, gold_id="child", parent_id="parent"),
        LinkingCase(text="b", type=EntityType.SYMPTOM, gold_id="other"),
        LinkingCase(text="c", type=EntityType.SYMPTOM, gold_id=None),
    ]
    outputs = [
        LinkedMention(
            entity=Entity(text="a", type=EntityType.SYMPTOM, id="wrong"),
            parents=(ParentLink(id="parent", hops=1, negated=False),),
        ),
        LinkedMention(entity=Entity(text="b", type=EntityType.SYMPTOM), clarification="Rõ hơn?"),
        LinkedMention(entity=Entity(text="c", type=EntityType.SYMPTOM), clarification="Rõ hơn?"),
    ]
    metrics = score_linking(cases, outputs, 1)
    assert (metrics.correct, metrics.total, metrics.recall_at_k) == (0, 2, 0.0)
    assert (metrics.parent_covered, metrics.parent_total) == (1, 1)
    assert (metrics.out_of_catalogue_asked, metrics.out_of_catalogue_total) == (1, 1)


def test_recall_counts_success_with_miss_in_denominator() -> None:
    cases = [
        LinkingCase(text="ho", type=EntityType.SYMPTOM, gold_id="id"),
        LinkingCase(text="sốt", type=EntityType.SYMPTOM, gold_id="id2"),
    ]
    outputs = [
        LinkedMention(entity=Entity(text="ho", type=EntityType.SYMPTOM, id="id")),
        LinkedMention(entity=Entity(text="sốt", type=EntityType.SYMPTOM)),
    ]
    assert score_linking(cases, outputs, 1).recall_at_k == 0.5
    with pytest.raises(ValueError, match="k=1"):
        score_linking(cases, outputs, 5)
