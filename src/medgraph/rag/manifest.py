"""Kiểm tra và nạp manifest corpus tài liệu bằng chứng cho RAG và đánh giá."""

import hashlib
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from medgraph.models.graph_records import SourceDocRecord

# Các giấy phép được phép lưu trữ văn bản trích nguyên văn trong repo.
ALLOWED_COMMITTED_LICENSES: frozenset[str] = frozenset(
    {
        "Vietnam Public Domain (Văn bản chuyên môn y tế BYT)",
        "ODC-BY 1.0",
        "MIT / CC-BY-4.0",
        "CC-BY-NC-SA-3.0-IGO",
    }
)

# Giấy phép có nội dung bên thứ ba: chỉ được phép đặt tại data/raw/ (không commit).
RAW_ONLY_LICENSES: frozenset[str] = frozenset(
    {
        "Public Domain with third-party copyrighted materials",
    }
)


class ManifestError(ValueError):
    """Lỗi chung khi đọc hoặc kiểm tra manifest corpus."""


class ManifestSourceError(ManifestError):
    """Lỗi khi source_id trong manifest không tồn tại trong sources.csv."""


class ManifestLicenseError(ManifestError):
    """Lỗi khi license không hợp lệ, không khớp sources.csv hoặc đặt sai thư mục."""


class ManifestHashError(ManifestError):
    """Lỗi khi SHA-256 thực tế của tệp không khớp với manifest."""


class CorpusDocumentEntry(BaseModel):
    """Một tài liệu được khai báo trong manifest corpus."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_id: str = Field(pattern=r"^SRC:", description="Mã nguồn trong data/seed/sources.csv")
    path: str = Field(min_length=1, description="Đường dẫn tới tệp Markdown nguyên văn")
    sha256: str = Field(
        min_length=64,
        max_length=64,
        pattern=r"^[0-9a-f]{64}$",
        description="SHA-256 hex (chữ thường) của tệp tài liệu",
    )
    license: str = Field(min_length=1, description="Giấy phép theo docs/05 và sources.csv")
    selected_sections: tuple[str, ...] = Field(
        default=(),
        description="Danh sách tên mục được chọn nạp (rỗng = nạp toàn bộ mục)",
    )
    covered_disease_ids: tuple[str, ...] = Field(
        default=(),
        description="Danh sách mã bệnh trong graph được tài liệu này bao phủ",
    )
    notes: str | None = Field(default=None, description="Ghi chú thêm về nguồn hoặc phạm vi")


class CorpusManifest(BaseModel):
    """Cấu trúc tệp data/corpus/manifest.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1, description="Phiên bản manifest")
    documents: tuple[CorpusDocumentEntry, ...] = Field(
        min_length=1, description="Danh sách tài liệu thuộc corpus"
    )
    uncovered_diseases: tuple[str, ...] = Field(
        default=(),
        description="Danh sách mã bệnh trong graph chưa có tài liệu bao phủ",
    )


def compute_file_sha256(file_path: Path) -> str:
    """Tính SHA-256 hex (chữ thường) của một tệp."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> CorpusManifest:
    """Đọc và parse tệp YAML manifest thành ``CorpusManifest``."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp manifest tại: {manifest_path}")
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ManifestError(f"Manifest '{manifest_path}' phải là ánh xạ YAML hợp lệ")
    return CorpusManifest.model_validate(raw)


def _is_under_raw_dir(doc_path: str) -> bool:
    normalized = doc_path.replace("\\", "/").lstrip("./")
    return normalized == "data/raw" or normalized.startswith("data/raw/")


def validate_manifest(
    manifest: CorpusManifest,
    *,
    repo_root: Path,
    sources: Mapping[str, SourceDocRecord],
    disease_ids: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Kiểm tra toàn vẹn manifest (nguồn, license, SHA-256) và trả về bệnh chưa bao phủ."""
    covered: set[str] = set()

    for entry in manifest.documents:
        source = sources.get(entry.source_id)
        if source is None:
            raise ManifestSourceError(
                f"source_id '{entry.source_id}' trong manifest không tồn tại trong sources.csv"
            )

        if entry.license != source.license:
            raise ManifestLicenseError(
                f"License của '{entry.source_id}' ('{entry.license}') "
                f"không khớp với sources.csv ('{source.license}')"
            )

        if entry.license in ALLOWED_COMMITTED_LICENSES:
            pass
        elif entry.license in RAW_ONLY_LICENSES:
            if not _is_under_raw_dir(entry.path):
                raise ManifestLicenseError(
                    f"Tài liệu '{entry.source_id}' có license hạn chế ('{entry.license}') "
                    "chỉ được phép đặt trong data/raw/, không lưu trong thư mục commit"
                )
        else:
            raise ManifestLicenseError(
                f"License '{entry.license}' của '{entry.source_id}' "
                "không thuộc danh sách được phép sử dụng theo docs/05"
            )

        doc_file = repo_root / entry.path
        if not doc_file.exists():
            raise FileNotFoundError(f"Không tìm thấy tệp tài liệu khai báo tại: {doc_file}")

        actual_hash = compute_file_sha256(doc_file)
        if actual_hash != entry.sha256:
            raise ManifestHashError(
                f"SHA-256 không khớp tại '{entry.path}': "
                f"manifest={entry.sha256}, thực tế={actual_hash}"
            )

        covered.update(entry.covered_disease_ids)

    return sorted(set(disease_ids) - covered)
