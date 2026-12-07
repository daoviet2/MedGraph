"""Ứng dụng FastAPI cho endpoint POST /analyze và GET /health."""

from fastapi import FastAPI, HTTPException, Request

from medgraph.models.schemas import Result
from medgraph.pipeline import AnalyzeInput, MedGraphPipeline


def create_app(pipeline: MedGraphPipeline | None = None) -> FastAPI:
    """Khởi tạo ứng dụng FastAPI; inject ``pipeline`` tại composition root."""
    app = FastAPI(
        title="MedGraph API",
        description="Hệ thống hỗ trợ phân tích triệu chứng hô hấp bằng GraphRAG (chỉ tham khảo).",
        version="0.1.0",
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
