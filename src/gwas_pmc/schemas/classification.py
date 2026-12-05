from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "trait_classification.v2"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TargetMatch(StrictModel):
    target_id: str = Field(pattern=r"^T\d{4,}$")
    confidence: Literal["high", "medium", "low"]
    rationale: str = Field(min_length=1, max_length=1000)


class TraitClassification(StrictModel):
    # Positional batch id (G001...), mapped back to the exact GWAS trait string by the workflow.
    id: str = Field(pattern=r"^G\d{3,}$")
    matches: list[TargetMatch]


class TraitClassificationBatch(StrictModel):
    items: list[TraitClassification]
