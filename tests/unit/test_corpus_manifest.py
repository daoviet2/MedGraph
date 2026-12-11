"""Unit test cho manifest corpus bằng chứng (F-035) và nạp tái lập."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

from medgraph.graph.seed_reader import read_seed
from medgraph.models.graph_records import SourceDocRecord
from medgraph.models.schemas import ReviewStatus
from medgraph.rag.manifest import (
    CorpusDocumentEntry,
    CorpusManifest,
    ManifestError,
    ManifestHashError,
    ManifestLicenseError,
    ManifestSourceError,
    compute_file_sha256,
    load_manifest,
    validate_manifest,
)
from medgraph.rag.validity import is_chunk_valid
from scripts.ingest_docs import ingest_manifest

SEED_DIR = Path("data/seed")
MANIFEST_PATH = Path("data/corpus/manifest.yaml")


def _source_record(source_id: str, license_str: str, status: str = "active") -> SourceDocRecord:
    return SourceDocRecord(
        id=source_id,
        title="Test Source",
        publisher="Test",
        year=2024,
        url="https://example.org",
        license=license_str,
        effective_from=date(2024, 1, 1),
        status=status,
        review_status=ReviewStatus.APPROVED,
    )


@pytest.mark.unit
def test_real_manifest_valid_and_idempotent_ingest(tmp_path: Path) -> None:
    manifest = load_manifest(MANIFEST_PATH)
    bundle = read_seed(SEED_DIR, only=["sources", "diseases"])
    sources = {s.id: s for s in bundle.sources}
    disease_ids = {d.id for d in bundle.diseases}

    uncovered = validate_manifest(
        manifest, repo_root=Path("."), sources=sources, disease_ids=disease_ids
    )
    assert set(uncovered) == set(manifest.uncovered_diseases)
    assert len(uncovered) == 34

    index_path = tmp_path / "chunks.jsonl"
    chunks_1, stats_1, _ = ingest_manifest(
        manifest_path=MANIFEST_PATH,
        seed_dir=SEED_DIR,
        index_path=index_path,
        repo_root=Path("."),
    )
    chunks_2, stats_2, _ = ingest_manifest(
        manifest_path=MANIFEST_PATH,
        seed_dir=SEED_DIR,
        index_path=index_path,
        repo_root=Path("."),
    )

    assert stats_1 is not None and stats_2 is not None
    assert stats_1.inserted == len(chunks_1)
    assert stats_2.inserted == 0
    assert stats_2.unchanged == len(chunks_1)
    assert [c.chunk_id for c in chunks_1] == [c.chunk_id for c in chunks_2]

    # Cả nguồn active và superseded đều được nạp để kiểm tra bộ lọc hiệu lực
    assert any(is_chunk_valid(c) for c in chunks_1)
    assert any(not is_chunk_valid(c) for c in chunks_1)


@pytest.mark.unit
def test_validate_manifest_rejects_bad_hash(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "---\nsource_id: SRC:BYT_COPD_2023\n---\n## Mục 1\nNội dung.\n", encoding="utf-8"
    )

    manifest = CorpusManifest(
        version="1.0.0",
        documents=(
            CorpusDocumentEntry(
                source_id="SRC:BYT_COPD_2023",
                path="doc.md",
                sha256="0" * 64,
                license="Vietnam Public Domain (Văn bản chuyên môn y tế BYT)",
            ),
        ),
    )
    sources = {
        "SRC:BYT_COPD_2023": _source_record(
            "SRC:BYT_COPD_2023", "Vietnam Public Domain (Văn bản chuyên môn y tế BYT)"
        )
    }

    with pytest.raises(ManifestHashError):
        validate_manifest(manifest, repo_root=tmp_path, sources=sources)


@pytest.mark.unit
def test_validate_manifest_rejects_unknown_source(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text("---\nsource_id: SRC:UNKNOWN\n---\n## Mục 1\nNội dung.\n", encoding="utf-8")

    manifest = CorpusManifest(
        version="1.0.0",
        documents=(
            CorpusDocumentEntry(
                source_id="SRC:UNKNOWN",
                path="doc.md",
                sha256=compute_file_sha256(doc),
                license="MIT / CC-BY-4.0",
            ),
        ),
    )

    with pytest.raises(ManifestSourceError):
        validate_manifest(manifest, repo_root=tmp_path, sources={})


@pytest.mark.unit
def test_validate_manifest_license_policies(tmp_path: Path) -> None:
    doc = tmp_path / "committed.md"
    doc.write_text("## Mục\nNội dung.\n", encoding="utf-8")
    digest = compute_file_sha256(doc)

    # License không nằm trong danh sách cho phép
    bad_license_manifest = CorpusManifest(
        version="1.0.0",
        documents=(
            CorpusDocumentEntry(
                source_id="SRC:PROP",
                path="committed.md",
                sha256=digest,
                license="All Rights Reserved",
            ),
        ),
    )
    with pytest.raises(ManifestLicenseError):
        validate_manifest(
            bad_license_manifest,
            repo_root=tmp_path,
            sources={"SRC:PROP": _source_record("SRC:PROP", "All Rights Reserved")},
        )

    # License hạn chế bên thứ ba đặt ngoài data/raw/ phải bị chặn
    restricted_outside_raw = CorpusManifest(
        version="1.0.0",
        documents=(
            CorpusDocumentEntry(
                source_id="SRC:MEDLINEPLUS",
                path="committed.md",
                sha256=digest,
                license="Public Domain with third-party copyrighted materials",
            ),
        ),
    )
    medline_sources = {
        "SRC:MEDLINEPLUS": _source_record(
            "SRC:MEDLINEPLUS", "Public Domain with third-party copyrighted materials"
        )
    }
    with pytest.raises(ManifestLicenseError):
        validate_manifest(restricted_outside_raw, repo_root=tmp_path, sources=medline_sources)

    # Đặt trong data/raw/ thì hợp lệ
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    raw_doc = raw_dir / "medline.md"
    raw_doc.write_text("## Mục\nNội dung.\n", encoding="utf-8")
    restricted_in_raw = CorpusManifest(
        version="1.0.0",
        documents=(
            CorpusDocumentEntry(
                source_id="SRC:MEDLINEPLUS",
                path="data/raw/medline.md",
                sha256=compute_file_sha256(raw_doc),
                license="Public Domain with third-party copyrighted materials",
            ),
        ),
    )
    assert validate_manifest(restricted_in_raw, repo_root=tmp_path, sources=medline_sources) == []


@pytest.mark.unit
def test_selected_sections_missing_raises(tmp_path: Path) -> None:
    doc = tmp_path / "doc.md"
    doc.write_text(
        "---\nsource_id: SRC:BYT_COPD_2023\n---\n## Mục A\nNội dung.\n", encoding="utf-8"
    )
    manifest_file = tmp_path / "manifest.yaml"
    manifest_file.write_text(
        yaml.safe_dump(
            {
                "version": "1.0.0",
                "documents": [
                    {
                        "source_id": "SRC:BYT_COPD_2023",
                        "path": "doc.md",
                        "sha256": compute_file_sha256(doc),
                        "license": "Vietnam Public Domain (Văn bản chuyên môn y tế BYT)",
                        "selected_sections": ["Mục Không Tồn Tại"],
                    }
                ],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    with pytest.raises(ManifestError):
        ingest_manifest(
            manifest_path=manifest_file,
            seed_dir=SEED_DIR,
            index_path=tmp_path / "chunks.jsonl",
            repo_root=tmp_path,
            dry_run=True,
        )


@pytest.mark.unit
def test_ingest_docs_cli_manifest_dry_run() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/ingest_docs.py",
            "--manifest",
            str(MANIFEST_PATH),
            "--seed-dir",
            str(SEED_DIR),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0
    assert "[DRY-RUN]" in proc.stdout
    assert "SRC:BYT_COPD_2023" in proc.stdout
    assert "SRC:BYT_COPD_2018" in proc.stdout
    assert "34 bệnh" in proc.stdout
