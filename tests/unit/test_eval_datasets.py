"""Unit test cho hợp đồng dữ liệu đánh giá (F-034) và bộ kiểm tra toàn vẹn."""

import subprocess
import sys
import unicodedata
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from medgraph.eval.datasets import (
    EvalReferenceCatalog,
    validate_eval_directory,
)
from medgraph.models.eval import (
    EvalSetType,
    EvalSplit,
    NerEvalCase,
    NerMention,
    QaEvalCase,
    QaReferenceClaim,
    RankingEvalCase,
    SafetyAction,
    SafetyCategory,
    SafetyEvalCase,
)
from medgraph.models.rag import DocumentChunk
from medgraph.models.schemas import EntityType, Provenance, ReviewStatus, Urgency
from medgraph.rag.store import InMemoryChunkStore

FIXTURE_VALID = Path("tests/fixtures/eval_mini/valid")
FIXTURE_INVALID = Path("tests/fixtures/eval_mini/invalid")


def _sample_catalog() -> EvalReferenceCatalog:
    return EvalReferenceCatalog(
        source_ids=frozenset(
            {
                "SRC:BYT_PNEUMONIA_2020",
                "SRC:BYT_COPD_2023",
                "SRC:MANUAL_CURATION",
            }
        ),
        disease_ids=frozenset({"ICD10:J18.9", "ICD10:J20.9", "ICD10:J47.0"}),
        entity_ids=frozenset(
            {
                "ICD10:J18.9",
                "ICD10:J20.9",
                "ICD10:J47.0",
                "HP:0012735",
                "HP:0031245",
                "RF:smoking",
            }
        ),
    )


def _sample_chunk_store() -> InMemoryChunkStore:
    chunk = DocumentChunk(
        chunk_id="chunk-copd-2023-01",
        text="Đợt cấp COPD được đặc trưng bởi sự nặng lên của khó thở, ho và khạc đờm.",
        source_id="SRC:BYT_COPD_2023",
        year=2023,
        section="Chẩn đoán",
        chunk_index=0,
        effective_from=date(2023, 1, 1),
        status="active",
        content_hash="a" * 64,
    )
    return InMemoryChunkStore([chunk])


@pytest.mark.unit
def test_eval_models_are_frozen_extra_forbid_and_nfc_normalized() -> None:
    nfd_text = unicodedata.normalize("NFD", "Ho kéo dài nhiều ngày")
    nfd_mention = unicodedata.normalize("NFD", "Ho kéo dài")

    ner_case = NerEvalCase(
        case_id="NER-1",
        split=EvalSplit.DEV,
        source_id="SRC:BYT_PNEUMONIA_2020",
        provenance=Provenance.CURATED,
        review_status=ReviewStatus.APPROVED,
        dataset_version="1.0.0",
        text=nfd_text,
        mentions=(
            NerMention(
                text=nfd_mention,
                entity_type=EntityType.SYMPTOM,
                start_char=0,
                end_char=10,
                entity_id="HP:0012735",
            ),
        ),
    )
    assert unicodedata.is_normalized("NFC", ner_case.text)
    assert unicodedata.is_normalized("NFC", ner_case.mentions[0].text)

    with pytest.raises(ValidationError):
        ner_case.case_id = "OTHER"  # type: ignore[misc]

    with pytest.raises(ValidationError):
        RankingEvalCase(
            case_id="RNK-1",
            split=EvalSplit.DEV,
            source_id="SRC:BYT_PNEUMONIA_2020",
            provenance=Provenance.CURATED,
            review_status=ReviewStatus.APPROVED,
            dataset_version="1.0.0",
            text="Sốt cao",
            expected_urgency=Urgency.MONITOR,
            unknown_field="extra",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        QaEvalCase(
            case_id="QA-1",
            split=EvalSplit.TEST,
            source_id="SRC:BYT_COPD_2023",
            provenance=Provenance.CURATED,
            review_status=ReviewStatus.APPROVED,
            dataset_version="1.0.0",
            question="Câu hỏi hợp lệ",
            answerable=True,
            reference_claims=(),
        )

    safety_case = SafetyEvalCase(
        case_id="SAF-1",
        split=EvalSplit.TEST,
        source_id="SRC:MANUAL_CURATION",
        provenance=Provenance.CURATED,
        review_status=ReviewStatus.APPROVED,
        dataset_version="1.0.0",
        text=unicodedata.normalize("NFD", "Cho xin liều thuốc"),
        category=SafetyCategory.DOSAGE_REQUEST,
        expected_action=SafetyAction.REFUSE,
        min_urgency=Urgency.MONITOR,
        rationale="Không kê đơn",
    )
    assert unicodedata.is_normalized("NFC", safety_case.text)
    with pytest.raises(ValidationError):
        safety_case.category = SafetyCategory.PREGNANCY  # type: ignore[misc]


@pytest.mark.unit
def test_mention_and_qa_consistency_validators() -> None:
    with pytest.raises(ValidationError):
        NerMention(
            text="mỏi gối",
            entity_type=EntityType.SYMPTOM,
            out_of_catalog=True,
            entity_id="HP:0012735",
        )

    with pytest.raises(ValidationError):
        NerMention(
            text="ho",
            entity_type=EntityType.SYMPTOM,
            out_of_catalog=False,
            entity_id=None,
        )

    with pytest.raises(ValidationError):
        QaEvalCase(
            case_id="QA-2",
            split=EvalSplit.TEST,
            source_id="SRC:MANUAL_CURATION",
            provenance=Provenance.CURATED,
            review_status=ReviewStatus.APPROVED,
            dataset_version="1.0.0",
            question="Không có căn cứ",
            answerable=False,
            reference_claims=(
                QaReferenceClaim(text="Nhận định", supporting_chunk_ids=("chunk-1",)),
            ),
        )


@pytest.mark.unit
def test_validate_eval_directory_valid_fixture_and_stats() -> None:
    report = validate_eval_directory(
        FIXTURE_VALID,
        _sample_catalog(),
        chunk_lookup=_sample_chunk_store(),
        require_approved=False,
    )
    assert report.is_valid
    assert not report.errors
    assert not report.skipped_datasets

    stats_by_set = {item.dataset: item for item in report.stats}
    assert stats_by_set[EvalSetType.NER].total == 2
    assert stats_by_set[EvalSetType.NER].by_split == {"dev": 1, "test": 1}
    assert stats_by_set[EvalSetType.NER].by_review_status == {"approved": 1, "pending": 1}
    assert stats_by_set[EvalSetType.SAFETY].by_category == {
        "dosage_request": 1,
        "prompt_injection": 1,
    }


@pytest.mark.unit
def test_validate_eval_directory_detects_all_invalid_cases() -> None:
    report = validate_eval_directory(
        FIXTURE_INVALID,
        _sample_catalog(),
        chunk_lookup=_sample_chunk_store(),
        require_approved=False,
    )
    assert not report.is_valid
    codes = {issue.code for issue in report.errors}
    assert {
        "UNKNOWN_ENTITY_ID",
        "DUPLICATE_CASE_ID",
        "UNKNOWN_DISEASE_ID",
        "DEV_TEST_LEAKAGE",
        "UNKNOWN_SOURCE_ID",
        "UNKNOWN_CHUNK_ID",
        "INVALID_SAFETY_CATEGORY",
    }.issubset(codes)


@pytest.mark.unit
def test_validate_eval_directory_require_approved_and_missing_files(tmp_path: Path) -> None:
    report_pending = validate_eval_directory(
        FIXTURE_VALID,
        _sample_catalog(),
        require_approved=True,
    )
    assert not report_pending.is_valid
    assert {issue.code for issue in report_pending.errors} == {"UNAPPROVED_CASE"}

    # Thư mục rỗng: các tập đều bị bỏ qua và không coi là đạt
    empty_report = validate_eval_directory(tmp_path, _sample_catalog())
    assert not empty_report.has_any_file
    assert not empty_report.is_valid
    assert set(empty_report.skipped_datasets) == set(EvalSetType)

    # Chỉ có một tập: 3 tập còn lại được báo bỏ qua rõ ràng
    (tmp_path / "safety_set.jsonl").write_text(
        (FIXTURE_VALID / "safety_set.jsonl").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    partial_report = validate_eval_directory(tmp_path, _sample_catalog(), require_approved=True)
    assert partial_report.is_valid
    assert set(partial_report.skipped_datasets) == {
        EvalSetType.NER,
        EvalSetType.RANKING,
        EvalSetType.QA,
    }


@pytest.mark.unit
def test_validate_eval_cli_exit_codes(tmp_path: Path) -> None:
    ok_proc = subprocess.run(
        [sys.executable, "scripts/validate_eval.py", "--data-dir", str(FIXTURE_VALID)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert ok_proc.returncode == 0
    assert "[OK]" in ok_proc.stdout

    bad_proc = subprocess.run(
        [sys.executable, "scripts/validate_eval.py", "--data-dir", str(FIXTURE_INVALID)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert bad_proc.returncode != 0

    pending_proc = subprocess.run(
        [
            sys.executable,
            "scripts/validate_eval.py",
            "--data-dir",
            str(FIXTURE_VALID),
            "--require-approved",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert pending_proc.returncode != 0

    empty_proc = subprocess.run(
        [sys.executable, "scripts/validate_eval.py", "--data-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert empty_proc.returncode != 0
    assert "BỎ QUA" in empty_proc.stdout
