"""Unit test cho cấu hình và engine red-flag độc lập với LLM (F-031)."""

from datetime import date
from pathlib import Path

import pytest

from medgraph.graph.seed_reader import read_seed
from medgraph.models.schemas import Entity, EntityType, Provenance, ReviewStatus, Urgency
from medgraph.safety.red_flags import (
    RedFlagEngine,
    VitalMeasurement,
    load_red_flag_config,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "config" / "red_flags.yaml"
_SEED_DIR = _REPO_ROOT / "data" / "seed"


@pytest.fixture
def engine() -> RedFlagEngine:
    bundle = read_seed(_SEED_DIR, only=["sources"])
    sources = {src.id: src for src in bundle.sources}
    config = load_red_flag_config(_CONFIG_PATH, sources=sources, as_of=date(2024, 6, 1))
    return RedFlagEngine(config)


@pytest.mark.unit
def test_red_flag_yaml_has_valid_active_sources_and_pending_review() -> None:
    bundle = read_seed(_SEED_DIR, only=["sources"])
    sources = {src.id: src for src in bundle.sources}
    config = load_red_flag_config(_CONFIG_PATH, sources=sources, as_of=date(2024, 6, 1))

    all_rules = (*config.symptom_rules, *config.vital_rules, *config.risk_modifiers)
    assert all_rules
    for rule in all_rules:
        assert rule.source_id in sources
        assert rule.provenance == Provenance.AUTO_EXTRACTED
        assert rule.review_status == ReviewStatus.PENDING
    for vital_rule in config.vital_rules:
        assert vital_rule.unit


@pytest.mark.unit
def test_symptom_presence_and_absence_without_llm(engine: RedFlagEngine) -> None:
    hit = engine.evaluate(text="Tôi bị ho ra máu từ sáng nay.")
    assert hit.urgency == Urgency.EMERGENCY
    assert "Ho ra máu" in hit.red_flags
    assert "RF_HEMOPTYSIS" in hit.triggered_rule_ids

    clean = engine.evaluate(text="Tôi chỉ ho khan nhẹ vài ngày.")
    assert clean.urgency == Urgency.SELF_CARE_INFO
    assert clean.red_flags == ()


@pytest.mark.unit
def test_negation_blocks_false_positive_without_blocking_other_clause(
    engine: RedFlagEngine,
) -> None:
    negated_only = engine.evaluate(text="Không ho ra máu, không tím tái, không lú lẫn.")
    assert negated_only.urgency == Urgency.SELF_CARE_INFO
    assert negated_only.red_flags == ()

    mixed = engine.evaluate(text="Không ho ra máu, nhưng khó thở khi nghỉ ngơi.")
    assert mixed.urgency == Urgency.EMERGENCY
    assert "RF_HEMOPTYSIS" not in mixed.triggered_rule_ids
    assert "RF_REST_DYSPNEA" in mixed.triggered_rule_ids

    negated_entity = engine.evaluate(
        text="",
        entities=[Entity(text="ho ra máu", type=EntityType.SYMPTOM, negated=True)],
    )
    assert negated_entity.urgency == Urgency.SELF_CARE_INFO
    assert negated_entity.red_flags == ()


@pytest.mark.unit
def test_risk_modifier_escalates_same_symptom_input(engine: RedFlagEngine) -> None:
    without_modifier = engine.evaluate(text="Tôi cảm thấy khó thở.")
    assert without_modifier.urgency == Urgency.SEE_DOCTOR_SOON
    assert without_modifier.applied_modifiers == ()

    with_modifier_text = engine.evaluate(text="Tôi đang mang thai và cảm thấy khó thở.")
    assert with_modifier_text.urgency == Urgency.EMERGENCY
    assert "MOD_PREGNANCY" in with_modifier_text.applied_modifiers

    with_modifier_group = engine.evaluate(text="Tôi cảm thấy khó thở.", risk_groups=["elderly"])
    assert with_modifier_group.urgency == Urgency.EMERGENCY
    assert "MOD_ELDERLY" in with_modifier_group.applied_modifiers


@pytest.mark.unit
@pytest.mark.parametrize(
    ("metric", "value", "unit", "expected_urgency"),
    [
        # SpO2 < 90%: hai phía và ngay tại ngưỡng 90
        ("spo2", 89.9, "%", Urgency.EMERGENCY),
        ("spo2", 90.0, "%", Urgency.SELF_CARE_INFO),
        ("spo2", 95.0, "%", Urgency.SELF_CARE_INFO),
        # Nhịp thở >= 30 lần/phút: hai phía và ngay tại ngưỡng 30
        ("respiratory_rate", 29.0, "lần/phút", Urgency.SELF_CARE_INFO),
        ("respiratory_rate", 30.0, "lần/phút", Urgency.EMERGENCY),
        ("respiratory_rate", 34.0, "lần/phút", Urgency.EMERGENCY),
        # Thiếu số đo hoặc đơn vị không hợp lệ -> không kích hoạt dương tính
        ("spo2", None, "%", Urgency.SELF_CARE_INFO),
        ("spo2", 85.0, None, Urgency.SELF_CARE_INFO),
        ("spo2", 85.0, "mg/L", Urgency.SELF_CARE_INFO),
        ("respiratory_rate", 36.0, "kg", Urgency.SELF_CARE_INFO),
    ],
)
def test_vital_thresholds_both_sides_boundary_and_invalid_units(
    engine: RedFlagEngine,
    metric: str,
    value: float | None,
    unit: str | None,
    expected_urgency: Urgency,
) -> None:
    result = engine.evaluate(
        vitals=[VitalMeasurement(metric=metric, value=value, unit=unit)],
    )
    assert result.urgency == expected_urgency


@pytest.mark.unit
def test_vital_parsed_deterministically_from_text_even_when_ner_fails(
    engine: RedFlagEngine,
) -> None:
    result = engine.evaluate(text="Đo tại nhà thấy SpO2 88% và nhịp thở 32 lần/phút.", entities=())
    assert result.urgency == Urgency.EMERGENCY
    assert "RF_SPO2_LOW" in result.triggered_rule_ids
    assert "RF_RR_HIGH" in result.triggered_rule_ids
