"""Bộ chia tài liệu theo mục và sinh chunk_id ổn định cho kho bằng chứng RAG."""

import hashlib
import re
import unicodedata
from collections.abc import Mapping
from datetime import date
from typing import Any

import yaml

from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.rag import DocumentChunk, RawSourceDocument

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FRONT_MATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.DOTALL)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class ChunkingError(ValueError):
    """Lỗi cơ sở khi chia tài liệu thành chunk."""


class MissingSourceError(ChunkingError):
    """Thiếu source_id hoặc source_id không tồn tại trong sources.csv."""


class MissingSectionError(ChunkingError):
    """Tài liệu thiếu mục (heading) hoặc có nội dung nằm ngoài mục."""


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _to_date(value: date | str | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def compute_content_hash(text: str) -> str:
    """Tính SHA-256 hex của đoạn văn đã chuẩn hóa NFC."""
    return hashlib.sha256(_nfc(text).strip().encode("utf-8")).hexdigest()


def compute_chunk_id(source_id: str, section: str, text: str) -> str:
    """Sinh chunk_id ổn định gắn chặt với (source_id, section, nội dung).

    Khi nội dung thay đổi, content_hash đổi theo nên ID cũ không bao giờ
    trỏ sang đoạn văn khác.
    """
    section_nfc = _nfc(section).strip()
    section_digest = hashlib.sha256(f"{source_id}\0{section_nfc}".encode()).hexdigest()[:8]
    content_digest = compute_content_hash(text)[:16]
    return f"{source_id}::{section_digest}::{content_digest}"


def parse_markdown_front_matter(raw_text: str) -> tuple[dict[str, Any], str]:
    """Tách YAML front-matter khỏi nội dung Markdown nếu có."""
    normalized = _nfc(raw_text)
    match = _FRONT_MATTER_RE.match(normalized)
    if not match:
        return {}, normalized
    meta_raw, body = match.group(1), match.group(2)
    parsed = yaml.safe_load(meta_raw) or {}
    if not isinstance(parsed, dict):
        raise ChunkingError("Front-matter YAML phải là một mapping (key: value)")
    return parsed, body


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Tách đoạn văn vượt quá max_chars theo ranh giới câu hoặc từ, giữ nguyên chữ gốc."""
    if len(paragraph) <= max_chars:
        return [paragraph]

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        # Không tách được theo câu: tách theo khoảng trắng từ
        words = paragraph.split()
        parts: list[str] = []
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) <= max_chars:
                current = candidate
            else:
                if current:
                    parts.append(current)
                if len(word) > max_chars:
                    for i in range(0, len(word), max_chars):
                        parts.append(word[i : i + max_chars])
                    current = ""
                else:
                    current = word
        if current:
            parts.append(current)
        return parts

    parts = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                parts.append(current)
            if len(sentence) > max_chars:
                parts.extend(_split_long_paragraph(sentence, max_chars))
                current = ""
            else:
                current = sentence
    if current:
        parts.append(current)
    return parts


def _pack_section_text(section_body: str, max_chars: int) -> list[str]:
    """Gom các đoạn văn trong cùng một mục thành các chunk <= max_chars."""
    paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", section_body) if p.strip()]
    if not paragraphs:
        return []

    atomic_units: list[str] = []
    for para in paragraphs:
        atomic_units.extend(_split_long_paragraph(para, max_chars))

    chunks: list[str] = []
    current = ""
    for unit in atomic_units:
        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = unit
    if current:
        chunks.append(current)
    return chunks


class SectionChunker:
    """Chia tài liệu y khoa theo từng mục heading và gắn metadata nguồn."""

    def __init__(self, *, max_chars: int = 800) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars phải lớn hơn 0")
        self.max_chars = max_chars

    def chunk_document(
        self,
        document: RawSourceDocument,
        sources: Mapping[str, SourceDocRecord],
    ) -> list[DocumentChunk]:
        """Chia tài liệu thành danh sách DocumentChunk, kiểm tra nguồn và mục bắt buộc."""
        source = sources.get(document.source_id)
        if source is None:
            raise MissingSourceError(
                f"source_id '{document.source_id}' không tồn tại trong sổ nguồn sources.csv"
            )

        sections = self._extract_sections(document.content)
        if not sections:
            raise MissingSectionError(
                f"Tài liệu '{document.source_id}' không có mục nội dung nào để truy vết"
            )

        eff_from = _to_date(source.effective_from)
        if eff_from is None:
            raise MissingSourceError(f"Nguồn '{source.id}' thiếu effective_from")
        eff_to = _to_date(source.effective_to)

        result: list[DocumentChunk] = []
        for section_title, section_path, body in sections:
            packed_texts = _pack_section_text(body, self.max_chars)
            for idx, chunk_text in enumerate(packed_texts):
                content_hash = compute_content_hash(chunk_text)
                chunk_id = compute_chunk_id(source.id, section_title, chunk_text)
                result.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_text,
                        source_id=source.id,
                        year=source.year,
                        section=section_title,
                        section_path=section_path,
                        chunk_index=idx,
                        effective_from=eff_from,
                        effective_to=eff_to,
                        status=source.status,
                        superseded_by=source.superseded_by,
                        content_hash=content_hash,
                        doc_version=document.doc_version,
                    )
                )

        if not result:
            raise MissingSectionError(
                f"Tài liệu '{document.source_id}' có mục nhưng không có đoạn văn bản nào"
            )
        return result

    @staticmethod
    def _extract_sections(content: str) -> list[tuple[str, tuple[str, ...], str]]:
        """Phân tích nội dung Markdown thành danh sách (section, section_path, body)."""
        lines = _nfc(content).splitlines()
        stack: list[tuple[int, str]] = []
        sections: list[tuple[str, tuple[str, ...], list[str]]] = []
        current_lines: list[str] | None = None

        for raw_line in lines:
            match = _HEADING_RE.match(raw_line.strip())
            if match:
                level = len(match.group(1))
                title = _nfc(match.group(2)).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                path = tuple(item[1] for item in stack)
                current_lines = []
                sections.append((title, path, current_lines))
                continue

            if current_lines is None:
                if raw_line.strip():
                    raise MissingSectionError(
                        "Tài liệu có nội dung nằm trước mục (heading) đầu tiên, "
                        "không thể truy vết mục"
                    )
            else:
                current_lines.append(raw_line)

        return [
            (title, path, "\n".join(body_lines).strip())
            for title, path, body_lines in sections
            if "\n".join(body_lines).strip()
        ]
