from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ParsedModel:
    value: BaseModel
    parse_method: str


class ModelOutputError(ValueError):
    """A model answer that fails a check. ``check`` names it: "json", "schema" or "semantic"."""

    def __init__(self, message: str, *, details: list[str] | None = None, check: str = "semantic"):
        super().__init__(message)
        self.details = details or []
        self.check = check


# Checks every model answer goes through, in order. An attempt is tagged with the first one it failed.
ANSWER_CHECKS = ("token_budget", "transport", "complete_answer", "json", "schema", "semantic")


def failed_check(exc: BaseException) -> str:
    """Name of the answer check an exception represents (see ANSWER_CHECKS); "other" for anything else."""
    from gwas_pmc.llm.client import ContextOverflowError, IncompleteCompletionError, LlmTransportError

    if isinstance(exc, ModelOutputError):
        return exc.check
    if isinstance(exc, ContextOverflowError):
        return "token_budget"
    if isinstance(exc, IncompleteCompletionError):
        return "complete_answer"
    if isinstance(exc, LlmTransportError):
        return "transport"
    return "other"


def parse_json_with_repair(raw: str) -> tuple[Any, str]:
    try:
        return json.loads(raw), "json"
    except json.JSONDecodeError as strict_error:
        try:
            import json_repair

            repaired = json_repair.loads(raw)
            return repaired, "json_repair"
        except Exception as repair_error:
            raise ModelOutputError(
                "model output is not parseable JSON",
                details=[str(strict_error), str(repair_error)],
                check="json",
            ) from repair_error


def validate_model(raw: str, model_type: type[T], *, preprocess=None) -> tuple[T, str]:
    obj, method = parse_json_with_repair(raw)
    if preprocess is not None:
        obj = preprocess(obj)
    try:
        return model_type.model_validate(obj), method
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}"
            for e in exc.errors()
        ]
        raise ModelOutputError("model output failed schema validation", details=errors, check="schema") from exc


def validate_classification_semantics(batch, input_ids: list[str], allowed_target_ids: set[str]) -> None:
    """Every supplied batch id appears exactly once; matches reference known targets at most once."""
    returned = [item.id for item in batch.items]
    if len(set(returned)) != len(returned):
        dupes = sorted({x for x in returned if returned.count(x) > 1})
        raise ModelOutputError("classification response contains duplicate item ids", details=dupes)
    if set(returned) != set(input_ids):
        missing = sorted(set(input_ids) - set(returned))
        extra = sorted(set(returned) - set(input_ids))
        raise ModelOutputError("classification ids do not match input batch", details=[f"missing={missing}", f"extra={extra}"])
    for item in batch.items:
        ids = [m.target_id for m in item.matches]
        bad = sorted(set(ids) - allowed_target_ids)
        if bad:
            raise ModelOutputError("classification contains unknown target IDs", details=bad)
        if len(ids) != len(set(ids)):
            raise ModelOutputError(f"classification contains duplicate target matches for item {item.id}")


def validate_extraction_semantics(extraction, *, rsid: str, topic: str, article_text: str | None = None) -> None:
    """Checks that make an extraction unusable and are worth a new model call.

    ``main_result_quote`` is not checked here: a quote that cannot be located in the article is set to null by
    ``gwas_pmc.llm.quotes.verify_quote`` (with the model's text kept for reviewers) instead of discarding the whole
    extraction. ``article_text`` is accepted for backward compatibility.
    """
    if extraction.rsid != rsid:
        raise ModelOutputError(f"extraction rsid {extraction.rsid!r} != task rsid {rsid!r}")
    if extraction.topic != topic:
        raise ModelOutputError(f"extraction topic {extraction.topic!r} != task topic {topic!r}")

    notes = extraction.notes_for_human_reviewer
    if notes and len(notes.split()) > 150:
        raise ModelOutputError("notes_for_human_reviewer exceeds 150 words")
