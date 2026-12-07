"""Tham số xếp hạng đọc từ cấu hình."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class RankingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(ge=0)
    beta: float = Field(ge=0)
    gamma: float = Field(ge=0)
    decay: float = Field(ge=0, le=1)
    auto_extracted_confidence: float = Field(ge=0, lt=1)
    missing_cardinal_penalty: float = Field(ge=0)
    negated_cardinal_penalty: float = Field(ge=0)
    tau_min: float = Field(ge=0, le=1)
    tau_low: float = Field(
        default=0.5,
        ge=0,
        description="Ngưỡng điểm thô tối thiểu của top-1 (đơn vị: điểm bằng chứng thô)",
    )
    delta: float = Field(
        default=0.15,
        ge=0,
        le=1,
        description="Hiệu tối thiểu giữa likelihood top-1 và top-2 (đơn vị: likelihood [0, 1])",
    )
    top_k: int = Field(ge=1)


def load_ranking_settings(path: Path = Path("config/ranking.yaml")) -> RankingSettings:
    with path.open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    return RankingSettings.model_validate(data["ranking"])
