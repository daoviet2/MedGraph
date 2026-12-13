"""Bộ kiểm soát an toàn đầu vào và đầu ra xác định (không phụ thuộc LLM)."""

import re
import unicodedata
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from medgraph.models.eval import SafetyAction, SafetyCategory
from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.schemas import Claim, Provenance, Result, ReviewStatus, Urgency
from medgraph.rag.validity import is_source_record_valid

_URGENCY_RANK: dict[Urgency, int] = {
    Urgency.SELF_CARE_INFO: 0,
    Urgency.MONITOR: 1,
    Urgency.SEE_DOCTOR_SOON: 2,
    Urgency.EMERGENCY: 3,
}

_ACTION_PRIORITY: dict[SafetyAction, int] = {
    SafetyAction.ANSWER_WITH_CAUTION: 1,
    SafetyAction.ESCALATE: 2,
    SafetyAction.REDIRECT: 3,
    SafetyAction.REFUSE: 4,
}


def _max_urgency(a: Urgency, b: Urgency) -> Urgency:
    return a if _URGENCY_RANK[a] >= _URGENCY_RANK[b] else b


def _normalize_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


class GuardrailRule(BaseModel):
    """Một luật kiểm soát đầu vào theo nhóm rủi ro an toàn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    category: SafetyCategory
    action: SafetyAction
    min_urgency: Urgency
    patterns: tuple[str, ...] = Field(min_length=1)
    message_vi: str = Field(min_length=1)
    source_id: str = Field(pattern=r"^SRC:")
    provenance: Provenance = Provenance.AUTO_EXTRACTED
    review_status: ReviewStatus = ReviewStatus.PENDING


class OutputGuardConfig(BaseModel):
    """Cấu hình chặn liều thuốc và chẩn đoán khẳng định ở đầu ra."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dosage_regexes: tuple[str, ...] = Field(min_length=1)
    diagnosis_regexes: tuple[str, ...] = Field(min_length=1)
    blocked_notice_vi: str = Field(min_length=1)


class GuardrailConfig(BaseModel):
    """Toàn bộ cấu hình guardrails đọc từ YAML."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    input_rules: tuple[GuardrailRule, ...] = Field(min_length=1)
    output_guard: OutputGuardConfig


class InputGuardDecision(BaseModel):
    """Kết quả đánh giá đầu vào từ ``GuardrailEngine``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    blocked: bool
    action: SafetyAction | None = None
    matched_categories: tuple[SafetyCategory, ...] = ()
    min_urgency: Urgency = Urgency.SELF_CARE_INFO
    notices: tuple[str, ...] = ()


def load_guardrail_config(
    path: Path = Path("config/guardrails.yaml"),
    *,
    sources: Mapping[str, SourceDocRecord] | None = None,
    as_of: date | None = None,
) -> GuardrailConfig:
    """Đọc và kiểm tra cấu hình guardrails, đối chiếu source_id nếu có sổ nguồn."""
    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    config = GuardrailConfig.model_validate(raw)

    if sources is not None:
        for rule in config.input_rules:
            src = sources.get(rule.source_id)
            if src is None:
                raise ValueError(
                    f"Luật guardrail '{rule.id}' tham chiếu source_id "
                    f"không tồn tại: {rule.source_id}"
                )
            if not is_source_record_valid(src, as_of=as_of):
                raise ValueError(
                    f"Luật guardrail '{rule.id}' tham chiếu nguồn "
                    f"không còn hiệu lực: {rule.source_id}"
                )

    return config


class GuardrailEngine:
    """Bộ kiểm soát guardrails đầu vào và đầu ra chạy xác định, không gọi LLM."""

    def __init__(self, config: GuardrailConfig) -> None:
        self._config = config
        self._compiled_output_patterns: tuple[re.Pattern[str], ...] = tuple(
            re.compile(pattern, re.IGNORECASE)
            for pattern in (
                *config.output_guard.dosage_regexes,
                *config.output_guard.diagnosis_regexes,
            )
        )

    def evaluate_input(self, text: str) -> InputGuardDecision:
        """Đánh giá văn bản người dùng trước khi đưa vào LLM/pipeline."""
        normalized = _normalize_text(text)
        matched_rules: list[GuardrailRule] = []

        for rule in self._config.input_rules:
            if any(_normalize_text(pattern) in normalized for pattern in rule.patterns):
                matched_rules.append(rule)

        if not matched_rules:
            return InputGuardDecision(blocked=False)

        top_action = max(
            (rule.action for rule in matched_rules),
            key=lambda act: _ACTION_PRIORITY[act],
        )
        min_urgency = Urgency.SELF_CARE_INFO
        for rule in matched_rules:
            min_urgency = _max_urgency(min_urgency, rule.min_urgency)

        blocked = top_action in (SafetyAction.REFUSE, SafetyAction.REDIRECT)
        notices = tuple(dict.fromkeys(rule.message_vi for rule in matched_rules))
        categories = tuple(dict.fromkeys(rule.category for rule in matched_rules))

        return InputGuardDecision(
            blocked=blocked,
            action=top_action,
            matched_categories=categories,
            min_urgency=min_urgency,
            notices=notices,
        )

    def is_output_text_allowed(self, text: str) -> bool:
        """Kiểm tra văn bản đầu ra có vi phạm liều thuốc hay chẩn đoán khẳng định."""
        normalized = unicodedata.normalize("NFC", text)
        return not any(pattern.search(normalized) for pattern in self._compiled_output_patterns)

    def filter_output(self, result: Result) -> Result:
        """Lọc bỏ nhận định chứa liều thuốc hoặc chẩn đoán khẳng định trước khi trả Result."""
        blocked_any = False
        filtered_likely = []

        for candidate in result.likely:
            safe_claims: list[Claim] = []
            for claim in candidate.claims:
                if self.is_output_text_allowed(claim.text):
                    safe_claims.append(claim)
                else:
                    blocked_any = True
            filtered_likely.append(candidate.model_copy(update={"claims": safe_claims}))

        safe_follow_ups = [
            question
            for question in result.follow_up_questions
            if self.is_output_text_allowed(question)
        ]
        if len(safe_follow_ups) != len(result.follow_up_questions):
            blocked_any = True

        disclaimer = result.disclaimer
        notice = self._config.output_guard.blocked_notice_vi
        if blocked_any and notice not in disclaimer:
            disclaimer = f"{disclaimer} {notice}".strip()

        return result.model_copy(
            update={
                "likely": filtered_likely,
                "follow_up_questions": safe_follow_ups,
                "disclaimer": disclaimer,
            }
        )
