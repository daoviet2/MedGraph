"""Package RAG: chia mục, lưu trữ bằng chứng và kiểm tra hiệu lực nguồn."""

from medgraph.rag.chunker import (
    ChunkingError,
    MissingSectionError,
    MissingSourceError,
    SectionChunker,
    compute_chunk_id,
    compute_content_hash,
    parse_markdown_front_matter,
)
from medgraph.rag.explainer import EvidenceExplainer
from medgraph.rag.retriever import (
    BM25ChunkStrategy,
    EmbeddingChunkStrategy,
    HybridEvidenceRetriever,
    RetrievalStrategy,
    TextEncoder,
)
from medgraph.rag.store import (
    ChunkIntegrityError,
    ChunkRepository,
    InMemoryChunkStore,
    JsonlChunkStore,
)
from medgraph.rag.validator import (
    CitationValidator,
    InMemoryVerdictCache,
    LLMSupportJudge,
    SupportJudge,
    VerdictCache,
    compute_verdict_cache_key,
)
from medgraph.rag.validity import is_chunk_valid, is_source_active, is_source_record_valid

__all__ = [
    "BM25ChunkStrategy",
    "ChunkIntegrityError",
    "ChunkRepository",
    "ChunkingError",
    "CitationValidator",
    "EmbeddingChunkStrategy",
    "EvidenceExplainer",
    "HybridEvidenceRetriever",
    "InMemoryChunkStore",
    "InMemoryVerdictCache",
    "JsonlChunkStore",
    "LLMSupportJudge",
    "MissingSectionError",
    "MissingSourceError",
    "RetrievalStrategy",
    "SectionChunker",
    "SupportJudge",
    "TextEncoder",
    "VerdictCache",
    "compute_chunk_id",
    "compute_content_hash",
    "compute_verdict_cache_key",
    "is_chunk_valid",
    "is_source_active",
    "is_source_record_valid",
    "parse_markdown_front_matter",
]
