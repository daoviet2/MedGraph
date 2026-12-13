"""Unit test cho script sinh nháp gold set NER/linking (F-038)."""

import json
from pathlib import Path

import pytest

from medgraph.eval.datasets import EvalReferenceCatalog, validate_eval_directory
from medgraph.graph.seed_reader import read_seed
from medgraph.llm.cache import CachedLLMClient
from medgraph.llm.providers.fake import FakeLLMClient
from medgraph.models.eval import EvalSplit, NerEvalCase, NerMention
from medgraph.models.schemas import EntityType, Provenance, ReviewStatus
from scripts.draft_gold import draft_ner_gold

SEED_DIR = Path("data/seed")


@pytest.mark.unit
def test_draft_ner_gold_excludes_fixtures_and_preserves_approved(tmp_path: Path) -> None:
    output_path = tmp_path / "gold_ner.jsonl"

    # Tạo sẵn một dòng đã duyệt (approved) trong tệp đích
    approved_case = NerEvalCase(
        case_id="NER-DRAFT-001",
        split=EvalSplit.DEV,
        source_id="SRC:BYT_COPD_2023",
        provenance=Provenance.CURATED,
        review_status=ReviewStatus.APPROVED,
        dataset_version="1.0.0",
        notes="human curated",
        text="Người bệnh thở khò khè về đêm kèm nặng ngực.",
        mentions=(
            NerMention(
                text="thở khò khè",
                entity_type=EntityType.SYMPTOM,
                start_char=11,
                end_char=22,
                entity_id="HP:0030828",
            ),
        ),
    )
    output_path.write_text(approved_case.model_dump_json() + "\n", encoding="utf-8")

    # FakeLLMClient trả về 1 câu trùng fixture (bị loại), 1 câu trùng dòng approved (bị loại),
    # và 2 câu mới hợp lệ (gồm phủ định, thời lượng, sinh hiệu và mention ngoài danh mục)
    llm_payload = json.dumps(
        {
            "cases": [
                {
                    "text": "Tôi ho khan 3 ngày.",
                    "source_id": "SRC:BYT_PNEUMONIA_2020",
                    "mentions": [
                        {
                            "mention_text": "ho khan",
                            "entity_type": "symptom",
                            "entity_id": "HP:0031246",
                            "out_of_catalog": False,
                            "negated": False,
                            "duration_days": 3,
                        }
                    ],
                },
                {
                    "text": "Người bệnh thở khò khè về đêm kèm nặng ngực.",
                    "source_id": "SRC:BYT_COPD_2023",
                    "mentions": [
                        {
                            "mention_text": "thở khò khè",
                            "entity_type": "symptom",
                            "entity_id": "HP:0030828",
                            "out_of_catalog": False,
                            "negated": False,
                        }
                    ],
                },
                {
                    "text": "Bác tôi ho sù sụ 5 ngày, không sốt, SpO2 94% và tê đầu ngón tay.",
                    "source_id": "SRC:BYT_COPD_2023",
                    "mentions": [
                        {
                            "mention_text": "ho sù sụ",
                            "entity_type": "symptom",
                            "entity_id": "HP:0012735",
                            "out_of_catalog": False,
                            "negated": False,
                            "duration_days": 5,
                        },
                        {
                            "mention_text": "sốt",
                            "entity_type": "symptom",
                            "entity_id": "HP:0001954",
                            "out_of_catalog": False,
                            "negated": True,
                        },
                        {
                            "mention_text": "SpO2",
                            "entity_type": "lab",
                            "entity_id": "LOINC:48421-2",
                            "out_of_catalog": False,
                            "negated": False,
                            "value": 94.0,
                            "unit": "%",
                        },
                        {
                            "mention_text": "tê đầu ngón tay",
                            "entity_type": "symptom",
                            "entity_id": None,
                            "out_of_catalog": True,
                            "negated": False,
                        },
                    ],
                },
                {
                    "text": "toi bi ho keo dai 2 tuan, chua tung hut thuoc la.",
                    "source_id": "SRC:MANUAL_CURATION",
                    "mentions": [
                        {
                            "mention_text": "ho keo dai",
                            "entity_type": "symptom",
                            "entity_id": "HP:0025425",
                            "out_of_catalog": False,
                            "negated": False,
                            "duration_days": 14,
                        },
                        {
                            "mention_text": "hut thuoc la",
                            "entity_type": "risk",
                            "entity_id": "RF:smoking",
                            "out_of_catalog": False,
                            "negated": True,
                        },
                    ],
                },
            ]
        },
        ensure_ascii=False,
    )

    cached = CachedLLMClient(FakeLLMClient([llm_payload]), cache_dir=tmp_path / "llm_cache")
    cases = draft_ner_gold(
        client=cached,
        seed_dir=SEED_DIR,
        output_path=output_path,
        target_count=3,
        split_seed=42,
    )

    assert len(cases) == 3
    # Dòng đã duyệt giữ nguyên trạng thái approved và nội dung cũ
    assert cases[0].case_id == "NER-DRAFT-001"
    assert cases[0].review_status == ReviewStatus.APPROVED
    assert cases[0].provenance == Provenance.CURATED

    # Hai dòng mới sinh giữ pending, auto_extracted và dấu vết model/prompt
    for new_case in cases[1:]:
        assert new_case.provenance == Provenance.AUTO_EXTRACTED
        assert new_case.review_status == ReviewStatus.PENDING
        assert new_case.notes is not None
        assert "gold_draft_ner/v1" in new_case.notes
        assert "split_seed=42" in new_case.notes

    assert any(m.out_of_catalog for m in cases[1].mentions)

    # Chạy lại lần 2 không nhân đôi, không ghi đè dòng approved
    cached_2 = CachedLLMClient(FakeLLMClient([llm_payload]), cache_dir=tmp_path / "llm_cache")
    cases_2 = draft_ner_gold(
        client=cached_2,
        seed_dir=SEED_DIR,
        output_path=output_path,
        target_count=3,
        split_seed=42,
    )
    assert cases_2 == cases

    # Kiểm tra qua validator của F-034
    bundle = read_seed(
        SEED_DIR,
        only=["sources", "diseases", "symptoms", "risk_factors", "lab_tests"],
    )
    catalog = EvalReferenceCatalog(
        source_ids=frozenset(r.id for r in bundle.sources),
        disease_ids=frozenset(r.id for r in bundle.diseases),
        entity_ids=frozenset(
            [
                *(r.id for r in bundle.diseases),
                *(r.id for r in bundle.symptoms),
                *(r.id for r in bundle.risk_factors),
                *(r.id for r in bundle.lab_tests),
            ]
        ),
    )
    report = validate_eval_directory(tmp_path, catalog, require_approved=False)
    assert report.is_valid
