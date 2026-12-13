"""Composition root dùng chung cho FastAPI và CLI đánh giá.

Ghép Neo4j repository, LLMClient (qua llm/factory + CachedLLMClient),
encoder, kho chunk, cấu hình ranking và red-flag thành ``MedGraphPipeline``.
Không dùng singleton hay biến global; tài nguyên đóng qua context manager hoặc lifespan.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from medgraph.config.linker import load_linker_settings
from medgraph.config.ranking import load_ranking_settings
from medgraph.config.settings import Settings, get_settings
from medgraph.graph.connection import create_neo4j_driver
from medgraph.graph.repository import Neo4jGraphRepository
from medgraph.graph.seed_reader import read_seed
from medgraph.llm.base import LLMClient
from medgraph.llm.cache import CachedLLMClient
from medgraph.llm.factory import create_llm_client
from medgraph.llm.prompts import PromptRegistry
from medgraph.models.rag import RawSourceDocument
from medgraph.nlp.extractor import EntityExtractor
from medgraph.nlp.linker import BgeM3Encoder, Encoder, HybridLinker
from medgraph.pipeline import MedGraphPipeline
from medgraph.rag.chunker import SectionChunker, parse_markdown_front_matter
from medgraph.rag.explainer import EvidenceExplainer
from medgraph.rag.manifest import load_manifest, validate_manifest
from medgraph.rag.retriever import HybridEvidenceRetriever
from medgraph.rag.store import ChunkRepository, InMemoryChunkStore, JsonlChunkStore
from medgraph.rag.validator import CitationValidator, InMemoryVerdictCache, LLMSupportJudge
from medgraph.safety.guardrails import GuardrailEngine, load_guardrail_config
from medgraph.safety.red_flags import RedFlagEngine, load_red_flag_config


class CompositionConfigError(ValueError):
    """Lỗi cấu hình bắt buộc bị thiếu hoặc không hợp lệ khi dựng pipeline."""


@dataclass
class PipelineResources:
    """Giữ ``MedGraphPipeline`` và tài nguyên cần đóng khi kết thúc vòng đời."""

    pipeline: MedGraphPipeline
    driver: Any | None = None
    ner_model: str = ""
    explainer_model: str = ""
    judge_model: str = ""

    def close(self) -> None:
        """Đóng Neo4j driver nếu được tạo bởi composition root."""
        if self.driver is not None:
            self.driver.close()
            self.driver = None


def _require_non_blank(value: str | None, key_name: str) -> str:
    if value is None or not value.strip():
        raise CompositionConfigError(f"Thiếu cấu hình bắt buộc: {key_name}")
    return value.strip()


def _validate_pipeline_settings(
    settings: Settings,
    *,
    require_chunk_source: bool = True,
) -> None:
    _require_non_blank(settings.neo4j_uri, "neo4j_uri")
    _require_non_blank(settings.neo4j_user, "neo4j_user")
    _require_non_blank(settings.neo4j_password, "neo4j_password")
    _require_non_blank(settings.ner_model, "ner_model")
    _require_non_blank(settings.explainer_model, "explainer_model")
    _require_non_blank(settings.judge_model, "judge_model")

    if settings.llm_provider == "fpt":
        api_key = (
            settings.fpt_api_key.get_secret_value() if settings.fpt_api_key is not None else None
        )
        _require_non_blank(api_key, "fpt_api_key")

    for key_name, path in (
        ("seed_dir", settings.seed_dir),
        ("red_flags_config_path", settings.red_flags_config_path),
        ("guardrails_config_path", settings.guardrails_config_path),
        ("ranking_config_path", settings.ranking_config_path),
    ):
        if not path.exists():
            raise CompositionConfigError(
                f"Thiếu tệp/thư mục cấu hình bắt buộc '{path}' (khóa: {key_name})"
            )

    if require_chunk_source and (
        not settings.chunks_index_path.exists() and not settings.corpus_manifest_path.exists()
    ):
        raise CompositionConfigError(
            "Thiếu kho chunk hoặc manifest corpus bắt buộc "
            "(khóa: chunks_index_path, corpus_manifest_path)"
        )


def _load_chunk_store(
    settings: Settings,
    sources_by_id: dict[str, Any],
    disease_ids: frozenset[str],
    *,
    repo_root: Path = Path("."),
) -> ChunkRepository:
    if settings.chunks_index_path.exists():
        return JsonlChunkStore(settings.chunks_index_path)

    if not settings.corpus_manifest_path.exists():
        raise CompositionConfigError(
            "Thiếu kho chunk hoặc manifest corpus bắt buộc "
            "(khóa: chunks_index_path, corpus_manifest_path)"
        )

    manifest = load_manifest(settings.corpus_manifest_path)
    validate_manifest(
        manifest,
        repo_root=repo_root,
        sources=sources_by_id,
        disease_ids=disease_ids,
    )
    chunker = SectionChunker()
    chunks = []
    for entry in manifest.documents:
        doc_path = repo_root / entry.path
        raw_text = doc_path.read_text(encoding="utf-8")
        meta, body = parse_markdown_front_matter(raw_text)
        doc_version = meta.get("doc_version")
        doc = RawSourceDocument(
            source_id=entry.source_id,
            content=body,
            doc_version=str(doc_version) if doc_version is not None else None,
        )
        doc_chunks = chunker.chunk_document(doc, sources_by_id)
        if entry.selected_sections:
            allowed = set(entry.selected_sections)
            doc_chunks = [c for c in doc_chunks if c.section in allowed]
        chunks.extend(doc_chunks)
    return InMemoryChunkStore(chunks)


def _build_cached_role_client(
    settings: Settings,
    model_name: str,
    llm_client_factory: Callable[[Settings], LLMClient],
) -> CachedLLMClient:
    role_settings = settings.model_copy(update={"fpt_model": model_name})
    client = llm_client_factory(role_settings)
    return CachedLLMClient(client, cache_dir=settings.cache_dir / "llm")


def build_pipeline_resources(
    settings: Settings | None = None,
    *,
    repository: Any | None = None,
    driver_factory: Callable[[Settings], Any] = create_neo4j_driver,
    llm_client_factory: Callable[[Settings], LLMClient] = create_llm_client,
    encoder_factory: Callable[[str], Encoder] = BgeM3Encoder,
    chunk_store: ChunkRepository | None = None,
    prompt_registry: PromptRegistry | None = None,
    repo_root: Path = Path("."),
) -> PipelineResources:
    """Dựng ``MedGraphPipeline`` thật từ ``Settings`` và các factory/adapter cấu hình."""
    cfg = settings or get_settings()
    _validate_pipeline_settings(cfg, require_chunk_source=chunk_store is None)

    seed_bundle = read_seed(cfg.seed_dir, only=["sources", "diseases"])
    sources_by_id = {src.id: src for src in seed_bundle.sources}
    disease_ids = frozenset(d.id for d in seed_bundle.diseases)

    driver = None
    active_repo = repository
    if active_repo is None:
        driver = driver_factory(cfg)
        active_repo = Neo4jGraphRepository(driver, batch_size=cfg.batch_size)

    try:
        active_chunk_store = (
            chunk_store
            if chunk_store is not None
            else _load_chunk_store(cfg, sources_by_id, disease_ids, repo_root=repo_root)
        )
        linker_settings = load_linker_settings(cfg.ranking_config_path)
        ranking_settings = load_ranking_settings(cfg.ranking_config_path)
        red_flag_config = load_red_flag_config(cfg.red_flags_config_path, sources=sources_by_id)
        guardrail_config = load_guardrail_config(cfg.guardrails_config_path, sources=sources_by_id)

        encoder = encoder_factory(linker_settings.embedding_model)
        registry = prompt_registry or PromptRegistry()

        ner_client = _build_cached_role_client(cfg, cfg.ner_model, llm_client_factory)
        explainer_client = _build_cached_role_client(cfg, cfg.explainer_model, llm_client_factory)
        judge_client = _build_cached_role_client(cfg, cfg.judge_model, llm_client_factory)

        extractor = EntityExtractor(ner_client, registry.get("extract", cfg.ner_prompt_version))
        linker = HybridLinker(
            active_repo,
            encoder,
            bm25_min_score=linker_settings.bm25_min_score,
            embedding_min_similarity=linker_settings.embedding_min_similarity,
        )
        retriever = HybridEvidenceRetriever(active_chunk_store, encoder)
        explainer = EvidenceExplainer(
            explainer_client, registry.get("explain", cfg.explainer_prompt_version)
        )
        judge = LLMSupportJudge(judge_client, registry.get("judge", cfg.judge_prompt_version))
        validator = CitationValidator(active_chunk_store, judge, cache=InMemoryVerdictCache())
        red_flag_engine = RedFlagEngine(red_flag_config)
        guardrail_engine = GuardrailEngine(guardrail_config)

        pipeline = MedGraphPipeline(
            red_flag_engine=red_flag_engine,
            extractor=extractor,
            linker=linker,
            evidence_provider=active_repo.ranking_evidence,
            ranking_settings=ranking_settings,
            retriever=retriever,
            explainer=explainer,
            validator=validator,
            guardrail_engine=guardrail_engine,
        )
        return PipelineResources(
            pipeline=pipeline,
            driver=driver,
            ner_model=cfg.ner_model,
            explainer_model=cfg.explainer_model,
            judge_model=cfg.judge_model,
        )
    except Exception:
        if driver is not None:
            driver.close()
        raise


@contextmanager
def open_pipeline(
    settings: Settings | None = None,
    **kwargs: Any,
) -> Generator[MedGraphPipeline, None, None]:
    """Context manager dựng ``MedGraphPipeline`` và tự động đóng tài nguyên khi thoát."""
    resources = build_pipeline_resources(settings, **kwargs)
    try:
        yield resources.pipeline
    finally:
        resources.close()
