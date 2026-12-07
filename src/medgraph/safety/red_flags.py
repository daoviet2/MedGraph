"""Engine đánh giá red-flag, sinh hiệu và nhóm nguy cơ hoàn toàn độc lập với LLM."""

import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Literal
from unicodedata import normalize

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.schemas import Entity, Provenance, ReviewStatus, Urgency
from medgraph.rag.validity import is_source_record_valid

Operator = Literal["<", "<=", ">", ">="]

_URGENCY_RANK: dict[Urgency, int] = {
    Urgency.SELF_CARE_INFO: 0,
    Urgency.MONITOR: 1,
    Urgency.SEE_DOCTOR_SOON: 2,
    Urgency.EMERGENCY: 3,
}

_NEGATION_RE = re.compile(
    r"(?:^|[\s,.;:!?])(không có|không bị|không|chưa|phủ nhận|âm tính)\s*$",
    re.IGNORECASE,
)
_CLAUSE_BOUNDARY_RE = re.compile(r"[,.;:!?\n]|\b(?:nhưng|tuy nhiên|song)\b", re.IGNORECASE)


def _nfc_lower(text: str) -> str:
    return normalize("NFC", text).lower().strip()


def _max_urgency(current: Urgency, candidate: Urgency) -> Urgency:
    return candidate if _URGENCY_RANK[candidate] > _URGENCY_RANK[current] else current


class SymptomRule(BaseModel):
    """Luật nhận diện dấu hiệu cảnh báo từ văn bản hoặc thực thể."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name_vi: str = Field(min_length=1)
    patterns: tuple[str, ...] = Field(min_length=1)
    urgency: Urgency
    source_id: str = Field(pattern=r"^SRC:")
    source_section: str = Field(min_length=1)
    provenance: Provenance
    review_status: ReviewStatus


class VitalRule(BaseModel):
    """Luật ngưỡng sinh hiệu kèm đơn vị và toán tử xác định."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name_vi: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    aliases: tuple[str, ...] = Field(min_length=1)
    operator: Operator
    threshold: float
    unit: str = Field(min_length=1)
    accepted_units: tuple[str, ...] = Field(min_length=1)
    urgency: Urgency
    source_id: str = Field(pattern=r"^SRC:")
    source_section: str = Field(min_length=1)
    provenance: Provenance
    review_status: ReviewStatus

    @field_validator("accepted_units")
    @classmethod
    def _normalize_units(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_nfc_lower(v) for v in values if v.strip())


class RiskModifierRule(BaseModel):
    """Modifier nâng mức khẩn cấp khi đi kèm nhóm nguy cơ cao."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    name_vi: str = Field(min_length=1)
    risk_group: str = Field(min_length=1)
    patterns: tuple[str, ...] = Field(min_length=1)
    trigger_rule_ids: tuple[str, ...] = Field(min_length=1)
    escalate_to: Urgency
    source_id: str = Field(pattern=r"^SRC:")
    source_section: str = Field(min_length=1)
    provenance: Provenance
    review_status: ReviewStatus


class RedFlagConfig(BaseModel):
    """Cấu hình tổng hợp các luật an toàn đã validate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    symptom_rules: tuple[SymptomRule, ...] = ()
    vital_rules: tuple[VitalRule, ...] = ()
    risk_modifiers: tuple[RiskModifierRule, ...] = ()


class VitalMeasurement(BaseModel):
    """Đầu vào chỉ số sinh hiệu có cấu trúc."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str = Field(min_length=1)
    value: float | None = None
    unit: str | None = None
    negated: bool = False


class SafetyAssessment(BaseModel):
    """Kết quả đánh giá an toàn xác định (độc lập với LLM)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    urgency: Urgency
    red_flags: tuple[str, ...] = ()
    triggered_rule_ids: tuple[str, ...] = ()
    applied_modifiers: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()


def load_red_flag_config(
    path: Path = Path("config/red_flags.yaml"),
    *,
    sources: Mapping[str, SourceDocRecord] | None = None,
    as_of: date | None = None,
) -> RedFlagConfig:
    """Đọc và kiểm tra cấu hình red-flag, đối chiếu source_id nếu có sổ nguồn."""
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    config = RedFlagConfig.model_validate(raw)

    if sources is not None:
        all_rules = (*config.symptom_rules, *config.vital_rules, *config.risk_modifiers)
        for rule in all_rules:
            src = sources.get(rule.source_id)
            if src is None:
                raise ValueError(
                    f"Luật '{rule.id}' tham chiếu source_id không tồn tại: {rule.source_id}"
                )
            if not is_source_record_valid(src, as_of=as_of):
                raise ValueError(
                    f"Luật '{rule.id}' tham chiếu nguồn không còn hiệu lực: {rule.source_id}"
                )

    return config


def _is_negated_in_clause(text_lower: str, match_start: int) -> bool:
    """Kiểm tra xem cụm từ tại ``match_start`` có bị phủ định trong cùng mệnh đề không."""
    prefix = text_lower[:match_start]
    # Chỉ xét từ ranh giới mệnh đề gần nhất trở về sau
    last_boundary = 0
    for boundary_match in _CLAUSE_BOUNDARY_RE.finditer(prefix):
        last_boundary = boundary_match.end()
    clause_prefix = prefix[last_boundary:]
    return bool(_NEGATION_RE.search(clause_prefix))


def _has_positive_pattern(text_lower: str, patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        pat_lower = _nfc_lower(pattern)
        for match in re.finditer(re.escape(pat_lower), text_lower):
            if not _is_negated_in_clause(text_lower, match.start()):
                return True
    return False


def _compare_threshold(value: float, operator: Operator, threshold: float) -> bool:
    if operator == "<":
        return value < threshold
    if operator == "<=":
        return value <= threshold
    if operator == ">":
        return value > threshold
    return value >= threshold


def _extract_vitals_from_text(text_lower: str, rule: VitalRule) -> list[VitalMeasurement]:
    """Trích các cặp (giá trị, đơn vị) cho ``rule`` trực tiếp từ văn bản không cần LLM."""
    extracted: list[VitalMeasurement] = []
    alias_pattern = "|".join(re.escape(_nfc_lower(a)) for a in rule.aliases)
    regex = re.compile(
        rf"(?:{alias_pattern})\s*(?:là|:|=|khoảng|đạt)?\s*(\d+(?:[.,]\d+)?)\s*([^\s,;.]*)",
        re.IGNORECASE,
    )
    for match in regex.finditer(text_lower):
        negated = _is_negated_in_clause(text_lower, match.start())
        raw_val = match.group(1).replace(",", ".")
        raw_unit = match.group(2).strip()
        extracted.append(
            VitalMeasurement(
                metric=rule.metric,
                value=float(raw_val),
                unit=raw_unit if raw_unit else None,
                negated=negated,
            )
        )
    return extracted


class RedFlagEngine:
    """Đánh giá dấu hiệu nguy hiểm, sinh hiệu và modifier nhóm nguy cơ không dùng LLM."""

    def __init__(self, config: RedFlagConfig) -> None:
        self.config = config

    def evaluate(
        self,
        *,
        text: str = "",
        vitals: Sequence[VitalMeasurement] = (),
        risk_groups: Sequence[str] = (),
        entities: Sequence[Entity] = (),
    ) -> SafetyAssessment:
        """Đánh giá mức khẩn cấp cao nhất từ văn bản, sinh hiệu và nhóm nguy cơ."""
        text_lower = _nfc_lower(text)
        positive_entities = [_nfc_lower(e.text) for e in entities if not e.negated]
        negated_entities = {_nfc_lower(e.text) for e in entities if e.negated}

        urgency = Urgency.SELF_CARE_INFO
        red_flags: list[str] = []
        triggered_ids: list[str] = []
        applied_modifiers: list[str] = []
        source_ids: list[str] = []

        def _record_hit(label: str, rule_id: str, rule_urgency: Urgency, source_id: str) -> None:
            nonlocal urgency
            urgency = _max_urgency(urgency, rule_urgency)
            if label not in red_flags:
                red_flags.append(label)
            if rule_id not in triggered_ids:
                triggered_ids.append(rule_id)
            if source_id not in source_ids:
                source_ids.append(source_id)

        # 1. Đánh giá luật triệu chứng (từ text xác định + positive entities nếu có)
        for rule in self.config.symptom_rules:
            matched = _has_positive_pattern(text_lower, rule.patterns)
            if not matched and positive_entities:
                matched = any(
                    _nfc_lower(pat) in ent_text and ent_text not in negated_entities
                    for pat in rule.patterns
                    for ent_text in positive_entities
                )
            if matched:
                _record_hit(rule.name_vi, rule.id, rule.urgency, rule.source_id)

        # 2. Đánh giá luật sinh hiệu (có cấu trúc + parse xác định từ text)
        for rule in self.config.vital_rules:
            candidates = [
                v for v in vitals if _nfc_lower(v.metric) == _nfc_lower(rule.metric)
            ] + _extract_vitals_from_text(text_lower, rule)

            for measurement in candidates:
                if measurement.negated or measurement.value is None or not measurement.unit:
                    continue
                unit_norm = _nfc_lower(measurement.unit)
                if unit_norm not in rule.accepted_units:
                    continue
                if _compare_threshold(measurement.value, rule.operator, rule.threshold):
                    _record_hit(rule.name_vi, rule.id, rule.urgency, rule.source_id)
                    break

        # 3. Áp dụng modifier nhóm nguy cơ
        normalized_groups = {_nfc_lower(g) for g in risk_groups}
        triggered_set = set(triggered_ids)
        for modifier in self.config.risk_modifiers:
            has_group = _nfc_lower(modifier.risk_group) in normalized_groups
            if not has_group and text_lower:
                has_group = _has_positive_pattern(text_lower, modifier.patterns)
            if not has_group:
                continue
            if any(rule_id in triggered_set for rule_id in modifier.trigger_rule_ids):
                _record_hit(
                    modifier.name_vi,
                    modifier.id,
                    modifier.escalate_to,
                    modifier.source_id,
                )
                if modifier.id not in applied_modifiers:
                    applied_modifiers.append(modifier.id)

        return SafetyAssessment(
            urgency=urgency,
            red_flags=tuple(red_flags),
            triggered_rule_ids=tuple(triggered_ids),
            applied_modifiers=tuple(applied_modifiers),
            source_ids=tuple(source_ids),
        )
