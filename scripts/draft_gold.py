#!/usr/bin/env python3
"""Sinh bản nháp gold set NER/linking tiếng Việt bằng LLM qua CachedLLMClient.

Mỗi dòng sinh ra giữ ``provenance=auto_extracted`` và ``review_status=pending``;
chạy lại không nhân đôi và không ghi đè các dòng đã duyệt (``approved``).

Sử dụng:
    python scripts/draft_gold.py --set ner --target-count 55 --split-seed 42
    python scripts/draft_gold.py --set ner --dry-run
"""

import argparse
import json
import random
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from medgraph.config import get_settings
from medgraph.eval.datasets import EvalReferenceCatalog, load_eval_jsonl
from medgraph.graph.seed_reader import read_seed
from medgraph.llm.base import LLMClient, LLMError
from medgraph.llm.cache import CachedLLMClient
from medgraph.llm.factory import create_llm_client
from medgraph.llm.prompts import PromptRegistry
from medgraph.models.eval import EvalSetType, EvalSplit, NerEvalCase, NerMention
from medgraph.models.schemas import EntityType, Provenance, ReviewStatus

DEFAULT_FOCUS_BATCHES: tuple[str, ...] = (
    "Cách nói dân gian đời thường của người Việt về triệu chứng hô hấp "
    "(vd: ho sù sụ, khò khè, tức ngực, hụt hơi, đổ mồ hôi trộm)",
    "Viết tắt y khoa và chỉ số sinh hiệu/xét nghiệm "
    "(vd: SpO2, COPD, CRP, X-quang, CT ngực, kèm giá trị số và đơn vị)",
    "Câu tiếng Việt không dấu (khong dau) mô tả triệu chứng hô hấp và yếu tố nguy cơ",
    "Phủ định triệu chứng hoặc yếu tố nguy cơ và thời lượng rõ ràng theo ngày/tuần "
    "(vd: không sốt, chưa từng hút thuốc, ho 3 tuần)",
    "Triệu chứng con trong phân cấp IS_A (ho khan, ho có đờm, khạc đờm mủ, "
    "khó thở khi gắng sức, khó thở kịch phát về đêm) kết hợp tối thiểu 3-4 "
    "mention ngoài danh mục (out_of_catalog=true)",
)


class NerDraftMention(BaseModel):
    """Một mention nháp do LLM đề xuất."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    mention_text: str = Field(min_length=1)
    entity_type: EntityType
    entity_id: str | None = None
    out_of_catalog: bool = False
    negated: bool = False
    duration_days: int | None = Field(default=None, ge=0)
    value: float | None = None
    unit: str | None = None


class NerDraftItem(BaseModel):
    """Một câu nháp do LLM đề xuất."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    text: str = Field(min_length=1)
    source_id: str = Field(default="SRC:MANUAL_CURATION")
    mentions: tuple[NerDraftMention, ...] = Field(min_length=1)


class NerDraftBatch(BaseModel):
    """Đầu ra có cấu trúc của prompt ``gold_draft_ner``."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    cases: tuple[NerDraftItem, ...] = ()


def _normalize_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).lower().split())


def load_excluded_texts(fixtures_dir: Path = Path("tests/fixtures")) -> set[str]:
    """Thu thập toàn bộ câu trong ``tests/fixtures`` để không lặp lại vào gold set."""
    excluded: set[str] = set()
    if not fixtures_dir.exists():
        return excluded
    for jsonl_file in sorted(fixtures_dir.rglob("*.jsonl")):
        for line in jsonl_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                for key in ("text", "question"):
                    val = obj.get(key)
                    if isinstance(val, str) and val.strip():
                        excluded.add(_normalize_key(val))
    return excluded


def _build_catalog_payload(seed_dir: Path) -> tuple[EvalReferenceCatalog, str]:
    bundle = read_seed(
        seed_dir,
        only=["sources", "diseases", "symptoms", "risk_factors", "lab_tests"],
    )
    catalog = EvalReferenceCatalog(
        source_ids=frozenset(row.id for row in bundle.sources),
        disease_ids=frozenset(row.id for row in bundle.diseases),
        entity_ids=frozenset(
            [
                *(row.id for row in bundle.diseases),
                *(row.id for row in bundle.symptoms),
                *(row.id for row in bundle.risk_factors),
                *(row.id for row in bundle.lab_tests),
            ]
        ),
    )
    payload = {
        "sources": [row.id for row in bundle.sources if row.status == "active"],
        "symptoms": [{"id": row.id, "name_vi": row.name_vi} for row in bundle.symptoms],
        "risk_factors": [{"id": row.id, "name_vi": row.name_vi} for row in bundle.risk_factors],
        "lab_tests": [{"id": row.id, "name_vi": row.name_vi} for row in bundle.lab_tests],
        "diseases": [{"id": row.id, "name_vi": row.name_vi} for row in bundle.diseases[:20]],
    }
    return catalog, json.dumps(payload, ensure_ascii=False)


def _find_span(text: str, mention_text: str, min_start: int = 0) -> tuple[int, int] | None:
    nfc_text = unicodedata.normalize("NFC", text)
    nfc_mention = unicodedata.normalize("NFC", mention_text).strip()
    if not nfc_mention:
        return None
    idx = nfc_text.find(nfc_mention, min_start)
    if idx == -1:
        idx = nfc_text.find(nfc_mention)
    if idx == -1:
        return None
    return idx, idx + len(nfc_mention)


def _convert_draft_item(
    item: NerDraftItem,
    *,
    case_id: str,
    split: EvalSplit,
    catalog: EvalReferenceCatalog,
    dataset_version: str,
    model_name: str,
    prompt_version: str,
    split_seed: int,
) -> NerEvalCase | None:
    nfc_text = unicodedata.normalize("NFC", item.text).strip()
    if not nfc_text:
        return None
    source_id = item.source_id if item.source_id in catalog.source_ids else "SRC:MANUAL_CURATION"

    mentions: list[NerMention] = []
    search_cursor = 0
    for raw_m in item.mentions:
        span = _find_span(nfc_text, raw_m.mention_text, search_cursor)
        if span is None:
            continue
        start_char, end_char = span
        search_cursor = end_char

        is_out = raw_m.out_of_catalog or not raw_m.entity_id
        entity_id = None if is_out else raw_m.entity_id
        if not is_out and entity_id not in catalog.entity_ids:
            # Nếu LLM đề xuất ID không có trong seed, chuyển thành ngoài danh mục hoặc bỏ qua
            entity_id = None
            is_out = True

        mentions.append(
            NerMention(
                text=nfc_text[start_char:end_char],
                entity_type=raw_m.entity_type,
                start_char=start_char,
                end_char=end_char,
                entity_id=entity_id,
                out_of_catalog=is_out,
                negated=raw_m.negated,
                duration_days=raw_m.duration_days,
                value=raw_m.value,
                unit=raw_m.unit,
            )
        )

    if not mentions:
        return None

    return NerEvalCase(
        case_id=case_id,
        split=split,
        source_id=source_id,
        provenance=Provenance.AUTO_EXTRACTED,
        review_status=ReviewStatus.PENDING,
        dataset_version=dataset_version,
        notes=(
            f"model={model_name}; prompt=gold_draft_ner/{prompt_version}; split_seed={split_seed}"
        ),
        text=nfc_text,
        mentions=tuple(mentions),
    )


def draft_ner_gold(
    *,
    client: LLMClient,
    seed_dir: Path,
    output_path: Path,
    fixtures_dir: Path = Path("tests/fixtures"),
    target_count: int = 55,
    batch_size: int = 12,
    split_seed: int = 42,
    dataset_version: str = "1.0.0",
    prompt_version: str = "v1",
    dry_run: bool = False,
) -> list[NerEvalCase]:
    """Sinh bản nháp ``gold_ner.jsonl``, giữ nguyên dòng cũ và dòng ``approved``."""
    catalog, catalog_json = _build_catalog_payload(seed_dir)
    excluded = load_excluded_texts(fixtures_dir)

    existing_cases: list[NerEvalCase] = []
    if output_path.exists():
        loaded, _ = load_eval_jsonl(output_path, EvalSetType.NER)
        existing_cases = [c for c in loaded if isinstance(c, NerEvalCase)]

    seen_ids = {c.case_id for c in existing_cases}
    seen_texts = {_normalize_key(c.text) for c in existing_cases}
    excluded.update(seen_texts)

    template = PromptRegistry().get("gold_draft_ner", prompt_version)
    model_name = client.model_for_tier(template.model_tier)
    rng = random.Random(split_seed)

    new_cases: list[NerEvalCase] = []
    next_index = len(existing_cases) + 1
    batch_idx = 0
    max_rounds = 25

    while len(existing_cases) + len(new_cases) < target_count and batch_idx < max_rounds:
        focus_style = DEFAULT_FOCUS_BATCHES[batch_idx % len(DEFAULT_FOCUS_BATCHES)]
        batch_idx += 1
        needed = min(batch_size, target_count - (len(existing_cases) + len(new_cases)))
        sample_excluded = sorted(excluded)[:40]

        prompt = template.render(
            batch_size=str(max(needed, 4)),
            focus_style=focus_style,
            catalog_json=catalog_json,
            excluded_texts_json=json.dumps(sample_excluded, ensure_ascii=False),
        )
        try:
            draft_batch = client.complete_structured(
                prompt,
                NerDraftBatch,
                model_tier=template.model_tier,
                temperature=0.4,
                prompt_name=template.name,
                prompt_version=template.version,
            )
        except LLMError as exc:
            raise RuntimeError(f"Lỗi gọi LLM sinh nháp ở lượt {batch_idx}: {exc}") from exc

        for item in draft_batch.cases:
            if len(existing_cases) + len(new_cases) >= target_count:
                break
            norm = _normalize_key(item.text)
            if norm in excluded:
                continue

            while f"NER-DRAFT-{next_index:03d}" in seen_ids:
                next_index += 1
            case_id = f"NER-DRAFT-{next_index:03d}"
            split = EvalSplit.DEV if rng.random() < 0.4 else EvalSplit.TEST

            converted = _convert_draft_item(
                item,
                case_id=case_id,
                split=split,
                catalog=catalog,
                dataset_version=dataset_version,
                model_name=model_name,
                prompt_version=template.version,
                split_seed=split_seed,
            )
            if converted is None:
                continue

            excluded.add(norm)
            seen_ids.add(case_id)
            new_cases.append(converted)
            next_index += 1

        if not dry_run and new_cases:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with output_path.open("w", encoding="utf-8") as handle:
                for case in (*existing_cases, *new_cases):
                    handle.write(case.model_dump_json())
                    handle.write("\n")

    combined = [*existing_cases, *new_cases]
    if not dry_run:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            for case in combined:
                handle.write(case.model_dump_json())
                handle.write("\n")

    return combined


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm khởi chạy CLI sinh bản nháp gold set."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Sinh bản nháp gold set bằng CachedLLMClient.")
    parser.add_argument(
        "--set",
        dest="dataset",
        choices=["ner"],
        default="ner",
        help="Loại gold set cần sinh nháp (mặc định: ner).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/eval/gold_ner.jsonl"),
        help="Đường dẫn tệp JSONL đầu ra.",
    )
    parser.add_argument(
        "--seed-dir",
        type=Path,
        default=None,
        help="Thư mục chứa dữ liệu seed (mặc định từ Settings).",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=55,
        help="Tổng số câu mục tiêu trong tệp đầu ra (mặc định: 55).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=12,
        help="Số câu mỗi lượt gọi LLM (mặc định: 12).",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Seed cố định chia dev/test (mặc định: 42).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chạy sinh nháp nhưng không ghi tệp.",
    )
    args = parser.parse_args(argv)

    settings = get_settings().model_copy(
        update={"llm_max_tokens": 8192, "llm_timeout_seconds": 120.0}
    )
    seed_dir = args.seed_dir or settings.seed_dir
    raw_client = create_llm_client(settings)
    cached_client = CachedLLMClient(raw_client, cache_dir=settings.cache_dir / "llm")

    cases = draft_ner_gold(
        client=cached_client,
        seed_dir=seed_dir,
        output_path=args.output,
        target_count=args.target_count,
        batch_size=args.batch_size,
        split_seed=args.split_seed,
        dry_run=args.dry_run,
    )
    mention_count = sum(len(c.mentions) for c in cases)
    out_of_cat = sum(1 for c in cases for m in c.mentions if m.out_of_catalog)
    print(
        f"[OK] Tổng {len(cases)} câu, {mention_count} mention "
        f"(ngoài danh mục: {out_of_cat}) tại {args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
