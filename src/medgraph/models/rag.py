"""Hợp đồng dữ liệu cho kho bằng chứng RAG (Value Objects bất biến)."""

import unicodedata
from datetime import date
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from medgraph.models.schemas import Claim


def _normalize_nfc(value: str) -> str:
    return unicodedata.normalize("NFC", value)


class DocumentChunk(BaseModel):
    """Một đoạn văn bản bằng chứng nằm trong đúng một mục của tài liệu nguồn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk_id: str = Field(min_length=1, description="Định danh ổn định gắn với nội dung chunk")
    text: str = Field(min_length=1, description="Văn bản gốc (chuẩn hóa NFC)")
    source_id: str = Field(pattern=r"^SRC:", description="Mã nguồn có trong sources.csv")
    year: int = Field(ge=1900, le=2100, description="Năm ban hành nguồn")
    section: str = Field(min_length=1, description="Tên mục chứa đoạn văn")
    section_path: tuple[str, ...] = Field(
        default=(),
        description="Đường dẫn phân cấp các mục từ cấp cao tới mục hiện tại",
    )
    chunk_index: int = Field(ge=0, description="Thứ tự chunk trong mục")
    effective_from: date = Field(description="Ngày bắt đầu hiệu lực của nguồn")
    effective_to: date | None = Field(default=None, description="Ngày hết hiệu lực nếu có")
    status: str = Field(min_length=1, description="Trạng thái hiệu lực của nguồn")
    superseded_by: str | None = Field(
        default=None,
        pattern=r"^SRC:",
        description="Mã nguồn thay thế nếu có",
    )
    content_hash: str = Field(
        min_length=64,
        max_length=64,
        description="SHA-256 hex của văn bản gốc để kiểm tra toàn vẹn",
    )
    doc_version: str | None = Field(default=None, description="Phiên bản tài liệu đầu vào")

    @field_validator("text", "section")
    @classmethod
    def _nfc_text(cls, value: str) -> str:
        normalized = _normalize_nfc(value).strip()
        if not normalized:
            raise ValueError("Trường văn bản không được rỗng")
        return normalized

    @field_validator("section_path")
    @classmethod
    def _nfc_section_path(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(_normalize_nfc(item).strip() for item in value if item.strip())


class RawSourceDocument(BaseModel):
    """Tài liệu đầu vào trước khi chia mục và lập chỉ mục."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(pattern=r"^SRC:", description="Mã nguồn trong sources.csv")
    content: str = Field(min_length=1, description="Nội dung tài liệu (Markdown có heading mục)")
    doc_version: str | None = Field(default=None, description="Phiên bản tài liệu")

    @field_validator("content")
    @classmethod
    def _nfc_content(cls, value: str) -> str:
        normalized = _normalize_nfc(value)
        if not normalized.strip():
            raise ValueError("Nội dung tài liệu không được rỗng")
        return normalized


class IngestStats(BaseModel):
    """Thống kê kết quả nạp chunk vào kho lưu trữ."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total_chunks: int = Field(ge=0)
    inserted: int = Field(ge=0)
    unchanged: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    """Kết quả truy xuất bằng chứng kèm điểm từng nhánh và điểm hợp nhất."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    chunk: DocumentChunk
    score: float = Field(ge=0.0, description="Điểm hợp nhất RRF")
    bm25_score: float | None = Field(default=None, description="Điểm BM25 nếu nhánh BM25 khớp")
    embedding_score: float | None = Field(
        default=None, description="Cosine similarity nếu nhánh embedding khớp"
    )
    bm25_rank: int | None = Field(default=None, ge=1, description="Thứ hạng (1-based) ở nhánh BM25")
    embedding_rank: int | None = Field(
        default=None, ge=1, description="Thứ hạng (1-based) ở nhánh embedding"
    )


class DraftClaim(BaseModel):
    """Nhận định thô do LLM sinh ra, chỉ gồm text và chunk_id."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, description="Nội dung nhận định tiếng Việt")
    chunk_id: str = Field(min_length=1, description="ID chunk được trích dẫn từ evidence")

    @field_validator("text", "chunk_id")
    @classmethod
    def _validate_non_blank(cls, value: str) -> str:
        normalized = _normalize_nfc(value).strip()
        if not normalized:
            raise ValueError("Trường văn bản không được để trống")
        return normalized


class ExplanationDraftBatch(BaseModel):
    """Schema đầu ra JSON của prompt explain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claims: tuple[DraftClaim, ...] = ()


class ExplanationResult(BaseModel):
    """Kết quả sinh giải thích, tách biệt thiếu bằng chứng khỏi lỗi LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["generated", "insufficient_evidence"]
    claims: tuple[Claim, ...] = ()


INSUFFICIENT_EVIDENCE_MESSAGE = "không đủ căn cứ"


class SupportVerdict(StrEnum):
    """Phán quyết mức ủng hộ của nguồn đối với một nhận định."""

    SUPPORTED = "supported"
    CONTRADICTED = "contradicted"
    INSUFFICIENT = "insufficient"


class JudgeVerdict(BaseModel):
    """Schema đầu ra cho bộ đánh giá lớp 2 (LLM-judge / NLI)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    verdict: SupportVerdict
    reason: str | None = None


class ValidationOutcome(BaseModel):
    """Kết quả kiểm chứng trích dẫn hai lớp cho một ứng viên."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    claims: tuple[Claim, ...] = ()
    rejected_count: int = Field(ge=0, default=0)
    status: Literal["validated", "insufficient_evidence", "not_checked"]
    message: str | None = None
