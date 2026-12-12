"""Ứng dụng FastAPI cho endpoint POST /analyze và GET /health."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request

from medgraph.composition import build_pipeline_resources
from medgraph.config.settings import Settings
from medgraph.models.schemas import Result
from medgraph.pipeline import AnalyzeInput, MedGraphPipeline


def create_app(
    pipeline: MedGraphPipeline | None = None,
    *,
    settings: Settings | None = None,
    **composition_kwargs: Any,
) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI; inject ``pipeline`` hoặc dùng lifespan từ composition root."""

    @asynccontextmanager
    async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
        if pipeline is not None:
            application.state.pipeline = pipeline
            yield
            return

        resources = build_pipeline_resources(settings, **composition_kwargs)
        application.state.pipeline = resources.pipeline
        try:
            yield
        finally:
            resources.close()

    app = FastAPI(
        title="MedGraph API",
        description="Hệ thống hỗ trợ phân tích triệu chứng hô hấp bằng GraphRAG (chỉ tham khảo).",
        version="0.1.0",
        lifespan=_lifespan,
    )
    app.state.pipeline = pipeline

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/analyze", response_model=Result)
    def analyze(payload: AnalyzeInput, request: Request) -> Result:
        active_pipeline: MedGraphPipeline | None = request.app.state.pipeline
        if active_pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="MedGraphPipeline chưa được cấu hình tại composition root",
            )
        return active_pipeline.analyze(payload)

    return app
