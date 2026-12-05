from __future__ import annotations

import importlib.resources
import json
from typing import Iterable

from gwas_pmc.schemas.classification import TraitClassificationBatch
from gwas_pmc.schemas.extraction import StudyExtraction
from gwas_pmc.util import sha256_text

CLASSIFICATION_PROMPT = "trait_classification_v2.txt"
EXTRACTION_PROMPT = "study_extraction_v3.txt"
CURRENT_PROMPTS = (CLASSIFICATION_PROMPT, EXTRACTION_PROMPT)


def load_prompt(name: str) -> str:
    return importlib.resources.files("gwas_pmc.prompts").joinpath(name).read_text(encoding="utf-8")


def _target_fields(target) -> tuple[str, str | None, str | None]:
    if isinstance(target, str):
        return target, None, None
    if isinstance(target, dict):
        return target["name"], target.get("definition"), target.get("search_term")
    return target.name, target.definition, target.search_term


def target_map(target_traits: Iterable) -> list[dict[str, str | None]]:
    """Stable target IDs (T0001...) in configuration order.

    Accepts plain strings (v0.1 configs) or TargetTrait objects/dicts with an optional expert definition.
    """
    out = []
    for i, target in enumerate(target_traits, start=1):
        name, definition, search_term = _target_fields(target)
        out.append({
            "target_id": f"T{i:04d}",
            "target_trait": name,
            "definition": definition,
            "search_term": search_term or name,
        })
    return out


def batch_item_ids(n: int) -> list[str]:
    """Short positional IDs used in classification prompts (G001, G002, ...).

    The model echoes these IDs instead of copying long trait strings verbatim; the pilot run showed that
    verbatim echo fails on non-breaking spaces and unusual punctuation.
    """
    width = max(3, len(str(n)))
    return [f"G{i:0{width}d}" for i in range(1, n + 1)]


def _targets_for_prompt(target_traits) -> list[dict]:
    rows = []
    for t in target_map(target_traits):
        row = {"target_id": t["target_id"], "target_trait": t["target_trait"]}
        if t["definition"]:
            row["expert_definition"] = t["definition"]
        rows.append(row)
    return rows


def render_classification_prompt(target_traits, gwas_traits: list[str]) -> tuple[str, str]:
    template = load_prompt(CLASSIFICATION_PROMPT)
    items = [{"id": i, "gwas_trait": t} for i, t in zip(batch_item_ids(len(gwas_traits)), gwas_traits)]
    prompt = (
        template.replace("{{TARGETS_JSON}}", json.dumps(_targets_for_prompt(target_traits), ensure_ascii=False, indent=2))
        .replace("{{GWAS_TRAITS_JSON}}", json.dumps(items, ensure_ascii=False, indent=2))
        .replace("{{SCHEMA_JSON}}", json.dumps(TraitClassificationBatch.model_json_schema(), ensure_ascii=False, indent=2))
    )
    return prompt, sha256_text(template)


def render_extraction_prompt(*, rsid: str, topic: str, article_text: str, topic_definition: str | None = None) -> tuple[str, str]:
    template = load_prompt(EXTRACTION_PROMPT)
    definition = topic_definition or "(no additional definition supplied; use the standard meaning of the topic)"
    prompt = (
        template.replace("{{RSID}}", rsid)
        .replace("{{TOPIC_DEFINITION}}", definition)
        .replace("{{TOPIC}}", topic)
        .replace("{{SCHEMA_JSON}}", json.dumps(StudyExtraction.model_json_schema(), ensure_ascii=False, indent=2))
        # Article text last so placeholder-like strings inside an article are never substituted.
        .replace("{{ARTICLE_TEXT}}", article_text)
    )
    return prompt, sha256_text(template)
