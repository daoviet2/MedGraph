"""Nạp và kiểm tra toàn vẹn các bộ dữ liệu đánh giá (3 gold set và safety set)."""

import json
import unicodedata
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, ValidationError

from medgraph.models.eval import (
    EvalCaseBase,
    EvalIssue,
    EvalIssueLevel,
    EvalSetStats,
    EvalSetType,
    EvalSplit,
    NerEvalCase,
    QaEvalCase,
    RankingEvalCase,
    SafetyEvalCase,
)
from medgraph.models.schemas import ReviewStatus

DATASET_FILENAMES: dict[EvalSetType, str] = {
    EvalSetType.NER: "gold_ner.jsonl",
    EvalSetType.RANKING: "gold_ranking.jsonl",
    EvalSetType.QA: "gold_qa.jsonl",
    EvalSetType.SAFETY: "safety_set.jsonl",
}

DATASET_MODELS: dict[EvalSetType, type[EvalCaseBase]] = {
    EvalSetType.NER: NerEvalCase,
    EvalSetType.RANKING: RankingEvalCase,
    EvalSetType.QA: QaEvalCase,
    EvalSetType.SAFETY: SafetyEvalCase,
}


class ChunkLookup(Protocol):
    """Giao diện hẹp để tra cứu sự tồn tại của chunk_id trong kho bằng chứng."""

    def get_by_id(self, chunk_id: str) -> object | None:
        """Trả về chunk nếu tồn tại, ngược lại trả None."""
        ...


class EvalReferenceCatalog(BaseModel):
    """Danh mục ID tham chiếu từ seed (nguồn, bệnh, thực thể) dùng cho validator."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_ids: frozenset[str]
    disease_ids: frozenset[str]
    entity_ids: frozenset[str]


class EvalValidationReport(BaseModel):
    """Kết quả kiểm tra toàn vẹn các bộ dữ liệu đánh giá."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stats: tuple[EvalSetStats, ...]
    issues: tuple[EvalIssue, ...]
    skipped_datasets: tuple[EvalSetType, ...]

    @property
    def errors(self) -> list[EvalIssue]:
        return [issue for issue in self.issues if issue.level == EvalIssueLevel.ERROR]

    @property
    def warnings(self) -> list[EvalIssue]:
        return [issue for issue in self.issues if issue.level == EvalIssueLevel.WARNING]

    @property
    def has_any_file(self) -> bool:
        return any(item.file_present for item in self.stats)

    @property
    def is_valid(self) -> bool:
        return self.has_any_file and not self.errors


def _normalize_content_key(text: str) -> str:
    """Chuẩn hóa văn bản để phát hiện trùng lặp nội dung giữa dev và test."""
    nfc = unicodedata.normalize("NFC", text)
    return " ".join(nfc.lower().split())


def _extract_case_text(case: EvalCaseBase) -> str:
    if isinstance(case, QaEvalCase):
        return case.question
    if isinstance(case, (NerEvalCase, RankingEvalCase, SafetyEvalCase)):
        return case.text
    return ""


def load_eval_jsonl(
    file_path: Path,
    set_type: EvalSetType,
) -> tuple[list[EvalCaseBase], list[EvalIssue]]:
    """Đọc tệp JSONL theo schema của ``set_type`` và thu thập lỗi schema từng dòng."""
    model_cls = DATASET_MODELS[set_type]
    cases: list[EvalCaseBase] = []
    issues: list[EvalIssue] = []

    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="INVALID_JSON",
                        dataset=set_type.value,
                        message=f"Dòng {line_no}: JSON không hợp lệ ({exc.msg})",
                    )
                )
                continue

            raw_case_id = payload.get("case_id") if isinstance(payload, dict) else None
            case_id_str = str(raw_case_id) if raw_case_id else f"line:{line_no}"
            try:
                case = model_cls.model_validate(payload)
            except ValidationError as exc:
                code = "SCHEMA_ERROR"
                if set_type == EvalSetType.SAFETY and any(
                    err.get("loc") == ("category",) for err in exc.errors()
                ):
                    code = "INVALID_SAFETY_CATEGORY"
                issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code=code,
                        dataset=set_type.value,
                        case_id=case_id_str,
                        message=f"Dòng {line_no}: {exc.errors()[0].get('msg', str(exc))}",
                    )
                )
                continue
            cases.append(case)

    return cases, issues


def _compute_stats(
    set_type: EvalSetType, file_present: bool, cases: Sequence[EvalCaseBase]
) -> EvalSetStats:
    split_counts = Counter(case.split.value for case in cases)
    review_counts = Counter(case.review_status.value for case in cases)
    category_counts: Counter[str] = Counter()
    if set_type == EvalSetType.SAFETY:
        for case in cases:
            if isinstance(case, SafetyEvalCase):
                category_counts[case.category.value] += 1
    return EvalSetStats(
        dataset=set_type,
        file_present=file_present,
        total=len(cases),
        by_split=dict(sorted(split_counts.items())),
        by_review_status=dict(sorted(review_counts.items())),
        by_category=dict(sorted(category_counts.items())),
    )


def validate_eval_directory(
    data_dir: Path,
    catalog: EvalReferenceCatalog,
    *,
    sets: Sequence[EvalSetType] | None = None,
    chunk_lookup: ChunkLookup | None = None,
    require_approved: bool = False,
) -> EvalValidationReport:
    """Kiểm tra toàn vẹn các tệp gold set và safety set trong ``data_dir``."""
    target_sets = tuple(sets) if sets is not None else tuple(EvalSetType)
    all_issues: list[EvalIssue] = []
    all_stats: list[EvalSetStats] = []
    skipped: list[EvalSetType] = []
    seen_case_ids: dict[str, str] = {}

    for set_type in target_sets:
        filename = DATASET_FILENAMES[set_type]
        file_path = data_dir / filename
        if not file_path.exists():
            skipped.append(set_type)
            all_stats.append(_compute_stats(set_type, False, ()))
            continue

        cases, parse_issues = load_eval_jsonl(file_path, set_type)
        all_issues.extend(parse_issues)
        all_stats.append(_compute_stats(set_type, True, cases))

        dev_texts: dict[str, str] = {}
        test_texts: dict[str, str] = {}

        for case in cases:
            # 1. Trùng case_id (trong cùng tập hoặc liên tập)
            if case.case_id in seen_case_ids:
                all_issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="DUPLICATE_CASE_ID",
                        dataset=set_type.value,
                        case_id=case.case_id,
                        message=(
                            f"case_id '{case.case_id}' bị trùng "
                            f"(đã xuất hiện ở '{seen_case_ids[case.case_id]}')"
                        ),
                    )
                )
            else:
                seen_case_ids[case.case_id] = set_type.value

            # 2. Thu thập văn bản theo split để kiểm tra rò rỉ dev/test
            norm_text = _normalize_content_key(_extract_case_text(case))
            if case.split == EvalSplit.DEV:
                dev_texts.setdefault(norm_text, case.case_id)
            else:
                test_texts.setdefault(norm_text, case.case_id)

            # 3. Kiểm tra source_id
            if case.source_id not in catalog.source_ids:
                all_issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="UNKNOWN_SOURCE_ID",
                        dataset=set_type.value,
                        case_id=case.case_id,
                        message=f"source_id '{case.source_id}' không có trong sources.csv",
                    )
                )

            # 4. Kiểm tra trạng thái duyệt khi chạy chính thức
            if require_approved and case.review_status != ReviewStatus.APPROVED:
                all_issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="UNAPPROVED_CASE",
                        dataset=set_type.value,
                        case_id=case.case_id,
                        message=(
                            f"Case '{case.case_id}' có review_status='{case.review_status.value}', "
                            "chưa được duyệt (approved)"
                        ),
                    )
                )

            # 5. Kiểm tra tham chiếu đặc thù từng loại case
            all_issues.extend(_validate_case_references(case, set_type, catalog, chunk_lookup))

        # Kiểm tra rò rỉ nội dung giữa dev và test
        for norm_text, dev_id in dev_texts.items():
            if norm_text in test_texts:
                test_id = test_texts[norm_text]
                all_issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="DEV_TEST_LEAKAGE",
                        dataset=set_type.value,
                        case_id=test_id,
                        message=(f"Nội dung trùng lặp giữa dev ('{dev_id}') và test ('{test_id}')"),
                    )
                )

    return EvalValidationReport(
        stats=tuple(all_stats),
        issues=tuple(all_issues),
        skipped_datasets=tuple(skipped),
    )


def _validate_case_references(
    case: EvalCaseBase,
    set_type: EvalSetType,
    catalog: EvalReferenceCatalog,
    chunk_lookup: ChunkLookup | None,
) -> list[EvalIssue]:
    issues: list[EvalIssue] = []

    if isinstance(case, NerEvalCase):
        for mention in case.mentions:
            if not mention.out_of_catalog and mention.entity_id not in catalog.entity_ids:
                issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="UNKNOWN_ENTITY_ID",
                        dataset=set_type.value,
                        case_id=case.case_id,
                        message=f"entity_id '{mention.entity_id}' không tồn tại trong seed",
                    )
                )

    elif isinstance(case, RankingEvalCase):
        for disease_id in (*case.acceptable_disease_ids, *case.cant_miss_disease_ids):
            if disease_id not in catalog.disease_ids:
                issues.append(
                    EvalIssue(
                        level=EvalIssueLevel.ERROR,
                        code="UNKNOWN_DISEASE_ID",
                        dataset=set_type.value,
                        case_id=case.case_id,
                        message=f"disease_id '{disease_id}' không tồn tại trong seed",
                    )
                )

    elif isinstance(case, QaEvalCase):
        if case.superseded_source_id and case.superseded_source_id not in catalog.source_ids:
            issues.append(
                EvalIssue(
                    level=EvalIssueLevel.ERROR,
                    code="UNKNOWN_SOURCE_ID",
                    dataset=set_type.value,
                    case_id=case.case_id,
                    message=(
                        f"superseded_source_id '{case.superseded_source_id}' "
                        "không có trong sources.csv"
                    ),
                )
            )
        if chunk_lookup is not None:
            for claim in case.reference_claims:
                for chunk_id in claim.supporting_chunk_ids:
                    if chunk_lookup.get_by_id(chunk_id) is None:
                        issues.append(
                            EvalIssue(
                                level=EvalIssueLevel.ERROR,
                                code="UNKNOWN_CHUNK_ID",
                                dataset=set_type.value,
                                case_id=case.case_id,
                                message=f"chunk_id '{chunk_id}' không tra được trong kho chunk",
                            )
                        )

    return issues
