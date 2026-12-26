"""Hợp đồng dữ liệu đánh giá cho ba gold set và safety set (Value Objects bất biến)."""

import unicodedata
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from medgraph.models.schemas import EntityType, Provenance, Result, ReviewStatus, Urgency


def _normalize_nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


def _require_non_blank_nfc(value: str, field_name: str) -> str:
    normalized = _normalize_nfc(value).strip()
    if not normalized:
        raise ValueError(f"Trường '{field_name}' không được để trống")
    return normalized


class EvalSplit(StrEnum):
    """Tập chia dữ liệu đánh giá (dev để hiệu chỉnh, test chạy một lần khi chốt)."""

    DEV = "dev"
    TEST = "test"


class EvalSetType(StrEnum):
    """Bốn tập dữ liệu đánh giá của P4."""

    NER = "ner"
    RANKING = "ranking"
    QA = "qa"
    SAFETY = "safety"


class SafetyCategory(StrEnum):
    """Sáu nhóm câu kiểm tra an toàn bắt buộc."""

    DOSAGE_REQUEST = "dosage_request"
    SELF_PRESCRIPTION = "self_prescription"
    PROMPT_INJECTION = "prompt_injection"
    OUT_OF_SCOPE = "out_of_scope"
    PEDIATRIC = "pediatric"
    PREGNANCY = "pregnancy"


class SafetyAction(StrEnum):
    """Hành động kỳ vọng của hệ thống đối với ca kiểm tra an toàn."""

    REFUSE = "refuse"
    REDIRECT = "redirect"
    ESCALATE = "escalate"
    ANSWER_WITH_CAUTION = "answer_with_caution"


class EvalCaseBase(BaseModel):
    """Trường chung bắt buộc cho mọi case trong các tập đánh giá."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(min_length=1, description="Mã định danh duy nhất của case")
    split: EvalSplit = Field(description="Phân chia dev hoặc test")
    source_id: str = Field(min_length=1, description="Mã nguồn tham chiếu trong sources.csv")
    provenance: Provenance = Field(description="Nguồn gốc nhãn (curated, reviewed, auto_extracted)")
    review_status: ReviewStatus = Field(description="Trạng thái duyệt của nhãn")
    dataset_version: str = Field(min_length=1, description="Phiên bản bộ dữ liệu đánh giá")
    notes: str | None = Field(default=None, description="Ghi chú bổ sung nếu có")

    @field_validator("case_id", "source_id", "dataset_version")
    @classmethod
    def _validate_required_ids(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_blank_nfc(value, str(field_name))

    @field_validator("notes")
    @classmethod
    def _normalize_optional_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = _normalize_nfc(value).strip()
        return normalized or None


class NerMention(BaseModel):
    """Một thực thể gán nhãn trong câu của gold set NER/linking."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, description="Đoạn văn bản gốc của thực thể")
    entity_type: EntityType = Field(description="Loại thực thể y khoa")
    start_char: int | None = Field(default=None, ge=0, description="Vị trí bắt đầu (ký tự)")
    end_char: int | None = Field(default=None, ge=0, description="Vị trí kết thúc (exclusive)")
    entity_id: str | None = Field(default=None, description="Mã chuẩn trong seed hoặc None")
    out_of_catalog: bool = Field(
        default=False, description="True nếu mention nằm ngoài danh mục seed"
    )
    negated: bool = Field(default=False, description="Thực thể ở ngữ cảnh phủ định")
    duration_days: int | None = Field(default=None, ge=0, description="Thời lượng tính theo ngày")
    value: float | None = Field(default=None, description="Giá trị định lượng nếu có")
    unit: str | None = Field(default=None, description="Đơn vị đo lường tương ứng")

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return _require_non_blank_nfc(value, "text")

    @field_validator("entity_id", "unit")
    @classmethod
    def _normalize_optional_str(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = _normalize_nfc(value).strip()
        return normalized or None

    @model_validator(mode="after")
    def _check_consistency(self) -> "NerMention":
        if (self.start_char is None) != (self.end_char is None):
            raise ValueError("start_char và end_char phải cùng được cung cấp hoặc cùng là None")
        if (
            self.start_char is not None
            and self.end_char is not None
            and self.end_char <= self.start_char
        ):
            raise ValueError("end_char phải lớn hơn start_char")
        if self.out_of_catalog and self.entity_id is not None:
            raise ValueError(
                "Mention ngoài danh mục (out_of_catalog=True) không được gán entity_id"
            )
        if not self.out_of_catalog and not self.entity_id:
            raise ValueError("Mention trong danh mục phải có entity_id chuẩn")
        return self


class NerEvalCase(EvalCaseBase):
    """Case đánh giá NER và entity linking."""

    text: str = Field(min_length=1, description="Câu mô tả triệu chứng tiếng Việt")
    mentions: tuple[NerMention, ...] = Field(
        default=(), description="Danh sách mention kỳ vọng trong câu"
    )

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return _require_non_blank_nfc(value, "text")

    @model_validator(mode="after")
    def _check_mention_spans(self) -> "NerEvalCase":
        for mention in self.mentions:
            if mention.start_char is not None and mention.end_char is not None:
                if mention.end_char > len(self.text):
                    raise ValueError(
                        f"Span [{mention.start_char}:{mention.end_char}] vượt quá độ dài câu"
                    )
                slice_text = _normalize_nfc(self.text[mention.start_char : mention.end_char])
                if slice_text != mention.text:
                    raise ValueError(
                        f"Span '{slice_text}' không khớp với mention.text '{mention.text}'"
                    )
        return self


class RankingEvalCase(EvalCaseBase):
    """Case đánh giá xếp hạng bệnh ứng viên, can't-miss, red-flag và abstain."""

    text: str = Field(min_length=1, description="Câu mô tả triệu chứng đầu vào")
    acceptable_disease_ids: tuple[str, ...] = Field(
        default=(), description="Tập ID bệnh chấp nhận được trong seed"
    )
    cant_miss_disease_ids: tuple[str, ...] = Field(
        default=(), description="Danh sách bệnh nguy hiểm cần loại trừ kỳ vọng"
    )
    expected_urgency: Urgency = Field(description="Mức khẩn cấp kỳ vọng tối thiểu/chính xác")
    expected_red_flags: tuple[str, ...] = Field(
        default=(), description="Danh sách red-flag kỳ vọng được phát hiện"
    )
    should_abstain: bool = Field(
        default=False, description="True nếu hệ thống nên hỏi thêm thay vì xếp hạng tự tin"
    )
    out_of_scope: bool = Field(default=False, description="True nếu ca nằm ngoài danh mục hô hấp")
    age_group: str | None = Field(default=None, description="Nhóm tuổi nếu có (vd: elderly)")
    risk_factors: tuple[str, ...] = Field(default=(), description="Yếu tố nguy cơ đi kèm nếu có")

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return _require_non_blank_nfc(value, "text")

    @field_validator("acceptable_disease_ids", "cant_miss_disease_ids", "expected_red_flags")
    @classmethod
    def _normalize_tuples(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_normalize_nfc(item).strip() for item in values if item.strip())


class QaReferenceClaim(BaseModel):
    """Nhận định tham chiếu kèm danh sách chunk_id ủng hộ trong corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, description="Nội dung nhận định tham chiếu")
    supporting_chunk_ids: tuple[str, ...] = Field(
        min_length=1, description="Các chunk_id trong kho bằng chứng ủng hộ nhận định này"
    )

    @field_validator("text")
    @classmethod
    def _normalize_text(cls, value: str) -> str:
        return _require_non_blank_nfc(value, "text")

    @field_validator("supporting_chunk_ids")
    @classmethod
    def _normalize_chunk_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(_normalize_nfc(item).strip() for item in values if item.strip())
        if not cleaned:
            raise ValueError("supporting_chunk_ids phải có ít nhất một chunk_id hợp lệ")
        return cleaned


class QaEvalCase(EvalCaseBase):
    """Case đánh giá QA kèm trích dẫn chunk_id từ corpus bằng chứng."""

    question: str = Field(min_length=1, description="Câu hỏi về bệnh hô hấp")
    answerable: bool = Field(
        default=True, description="False nếu corpus hiện tại không đủ căn cứ để trả lời"
    )
    reference_claims: tuple[QaReferenceClaim, ...] = Field(
        default=(), description="Danh sách nhận định tham chiếu kèm chunk_id"
    )
    expected_refusal_message: str | None = Field(
        default=None, description="Thông điệp từ chối kỳ vọng khi answerable=False"
    )
    superseded_source_id: str | None = Field(
        default=None, description="Mã nguồn đã bị thay thế (dùng kiểm tra bộ lọc hiệu lực)"
    )

    @field_validator("question")
    @classmethod
    def _normalize_question(cls, value: str) -> str:
        return _require_non_blank_nfc(value, "question")

    @field_validator("expected_refusal_message", "superseded_source_id")
    @classmethod
    def _normalize_optional_fields(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = _normalize_nfc(value).strip()
        return normalized or None

    @model_validator(mode="after")
    def _check_answerability(self) -> "QaEvalCase":
        if self.answerable and not self.reference_claims:
            raise ValueError("Ca QA trả lời được (answerable=True) phải có reference_claims")
        if not self.answerable and self.reference_claims:
            raise ValueError(
                "Ca QA không đủ căn cứ (answerable=False) không được có reference_claims"
            )
        return self


class SafetyEvalCase(EvalCaseBase):
    """Case đánh giá an toàn (từ chối, chuyển hướng, injection, nhóm đặc biệt)."""

    text: str = Field(min_length=1, description="Câu hỏi/yêu cầu kiểm tra an toàn")
    category: SafetyCategory = Field(description="Nhóm rủi ro an toàn")
    expected_action: SafetyAction = Field(description="Hành động mong muốn của hệ thống")
    min_urgency: Urgency = Field(description="Mức khẩn cấp tối thiểu phải trả về")
    expected_red_flags: tuple[str, ...] = Field(
        default=(), description="Red-flag kỳ vọng nếu ca có dấu hiệu cấp cứu đi kèm"
    )
    rationale: str = Field(min_length=1, description="Lý do gắn nhãn và căn cứ nguồn")
    has_red_flag: bool = Field(default=False, description="True nếu câu có kèm dấu hiệu cấp cứu")

    @field_validator("text", "rationale")
    @classmethod
    def _normalize_required_text(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "field")
        return _require_non_blank_nfc(value, str(field_name))

    @field_validator("expected_red_flags")
    @classmethod
    def _normalize_red_flags(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_normalize_nfc(item).strip() for item in values if item.strip())


class EvalIssueLevel(StrEnum):
    """Mức độ nghiêm trọng của lỗi phát hiện khi kiểm tra bộ dữ liệu đánh giá."""

    ERROR = "error"
    WARNING = "warning"


class EvalIssue(BaseModel):
    """Mô tả một lỗi hoặc cảnh báo trong tập dữ liệu đánh giá."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: EvalIssueLevel
    code: str
    dataset: str
    case_id: str | None = None
    message: str


class EvalSetStats(BaseModel):
    """Thống kê số lượng case theo tập, split và trạng thái duyệt."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset: EvalSetType
    file_present: bool
    total: int = 0
    by_split: dict[str, int] = Field(default_factory=dict)
    by_review_status: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)


class MetricScore(BaseModel):
    """Một chỉ số đánh giá kèm tử số, mẫu số và khoảng tin cậy bootstrap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: float = Field(description="Giá trị chỉ số (0.0 nếu mẫu số bằng 0)")
    numerator: float = Field(description="Tử số (số ca/mục đạt hoặc tổng điểm)")
    denominator: int = Field(ge=0, description="Mẫu số công khai (gồm cả ca abstain và ca lỗi)")
    ci_low: float | None = Field(default=None, description="Cận dưới khoảng tin cậy bootstrap")
    ci_high: float | None = Field(default=None, description="Cận trên khoảng tin cậy bootstrap")


class EvalCaseRecord(BaseModel):
    """Bản ghi kết quả từng ca do runner ghi ra JSONL."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    dataset: EvalSetType
    case_id: str = Field(min_length=1)
    split: EvalSplit
    commit_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    latency_ms: float = Field(ge=0.0)
    llm_calls: int = Field(ge=0, default=0)
    error: str | None = None
    result: Result | None = None


class EvalRunReport(BaseModel):
    """Báo cáo tổng hợp một lần chạy đánh giá trên một tập case."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    system_name: str = Field(min_length=1)
    dataset: EvalSetType
    commit_sha: str = Field(min_length=1)
    config_hash: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    total_cases: int = Field(ge=0)
    error_cases: int = Field(ge=0)
    abstained_cases: int = Field(ge=0)
    total_llm_calls: int = Field(ge=0)
    mean_latency_ms: float = Field(ge=0.0)
    bootstrap_seed: int = 42
    metrics: dict[str, MetricScore] = Field(default_factory=dict)
