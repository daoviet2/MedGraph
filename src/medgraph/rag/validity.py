"""Tiêu chí hiệu lực nguồn dùng chung cho chunker, retrieval, validator và trích nguyên văn."""

from datetime import date

from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.rag import DocumentChunk


def _coerce_date(value: date | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def is_source_active(
    *,
    status: str,
    effective_from: date | str,
    effective_to: date | str | None = None,
    superseded_by: str | None = None,
    as_of: date | None = None,
) -> bool:
    """Kiểm tra một nguồn có còn hiệu lực tại ngày ``as_of`` hay không."""
    if status != "active" or superseded_by is not None:
        return False

    check_date = as_of or date.today()
    start = _coerce_date(effective_from)
    end = _coerce_date(effective_to)
    if start is None or check_date < start:
        return False
    if end is not None and check_date > end:
        return False
    return True


def is_chunk_valid(chunk: DocumentChunk, *, as_of: date | None = None) -> bool:
    """Kiểm tra một chunk có thuộc nguồn còn hiệu lực tại ngày ``as_of`` hay không."""
    return is_source_active(
        status=chunk.status,
        effective_from=chunk.effective_from,
        effective_to=chunk.effective_to,
        superseded_by=chunk.superseded_by,
        as_of=as_of,
    )


def is_source_record_valid(source: SourceDocRecord, *, as_of: date | None = None) -> bool:
    """Kiểm tra một SourceDocRecord có còn hiệu lực tại ngày ``as_of`` hay không."""
    return is_source_active(
        status=source.status,
        effective_from=source.effective_from,
        effective_to=source.effective_to,
        superseded_by=source.superseded_by,
        as_of=as_of,
    )
