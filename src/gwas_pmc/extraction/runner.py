from __future__ import annotations

import json
import logging
from pathlib import Path

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.llm.client import ContextOverflowError, IncompleteCompletionError, SGLangClient
from gwas_pmc.llm.parsing import ModelOutputError, failed_check, validate_extraction_semantics, validate_model
from gwas_pmc.llm.quotes import QUOTE_CHECK_VERSION, verify_quote
from gwas_pmc.pmc.parser import PARSER_VERSION
from gwas_pmc.pmc.runner import PARSE
from gwas_pmc.parquet_io import iter_parquet_rows, parquet_num_rows
from gwas_pmc.prompt_templates import render_extraction_prompt, target_map
from gwas_pmc.schemas.extraction import StudyExtraction
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import bounded_thread_map, fingerprint, sha256_text

log = logging.getLogger(__name__)
TASK_TYPE = "study_extraction"


def _require_pyarrow():
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for extraction stage input") from exc
    return pq


def iter_study_pairs(path: str | Path):
    yield from iter_parquet_rows(path, columns=["target_id", "target_trait", "rsid", "pmcid"])


def load_study_pairs(path: str | Path) -> list[dict]:
    # Convenience helper for small tests/tools. Production runners stream via iter_study_pairs.
    return list(iter_study_pairs(path))


def task_key(pair: dict) -> str:
    return f"{pair['target_id']}:{pair['rsid']}:{pair['pmcid']}"


def _load_article(ledger: TaskLedger, pmcid: str) -> tuple[dict, str]:
    parsed_task = ledger.get(PARSE, pmcid)
    if parsed_task.state != "succeeded" or not parsed_task.output_path:
        raise RuntimeError(f"parsed PMC document is unavailable for {pmcid}")
    path = Path(parsed_task.output_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("parser_version") != PARSER_VERSION:
        # Extraction must see the same article text the quote check uses; re-parsing needs no downloads.
        raise RuntimeError(
            f"parsed text for {pmcid} was made by parser {data.get('parser_version')!r}, current is {PARSER_VERSION!r}: "
            "run `gwas-pmc pmc` first (re-parses the cached XML, no downloads)"
        )
    return data, parsed_task.output_sha256 or ""


def topic_definitions(config: WorkflowConfig) -> dict[str, str | None]:
    return {t["target_id"]: t["definition"] for t in target_map(config.input.target_traits)}


# Request-budget settings decide whether a request is sent and how long its answer may be, not what a valid answer
# is, so they are not part of a task's identity: changing them never re-runs finished extractions. Fingerprints made
# before 0.3.1 included them; scripts/rekey_extraction_tasks.py converts those without re-running anything.
BUDGET_SETTINGS = ("context_window", "output_token_cap", "minimum_output_tokens", "context_safety_margin")
EXCEEDS_CONTEXT = "exceeds_context"


def extraction_fingerprint_basis(config: WorkflowConfig, pair: dict, article_hash: str, article_text: str) -> dict:
    """Everything a finished extraction depends on: task, article text, prompt, schema, model and sampling."""
    prompt, prompt_template_hash = render_extraction_prompt(
        rsid=pair["rsid"], topic=pair["target_trait"], article_text=article_text,
        topic_definition=topic_definitions(config).get(pair["target_id"]),
    )
    return {
        "target_id": pair["target_id"],
        "target_trait": pair["target_trait"],
        "rsid": pair["rsid"],
        "pmcid": pair["pmcid"],
        "article_hash": article_hash,
        "prompt_template_hash": prompt_template_hash,
        "prompt_hash": sha256_text(prompt),
        "schema": StudyExtraction.model_json_schema(),
        "model": config.llm.model,
        "model_revision": config.llm.model_revision,
        "tokenizer": config.llm.tokenizer,
        "tokenizer_revision": config.llm.tokenizer_revision,
        "temperature": config.llm.temperature,
        "separate_reasoning": config.llm.separate_reasoning,
        "extra_request_body": config.llm.request_body_for("extraction"),
        "use_json_schema_response_format": config.llm.use_json_schema_response_format,
        "semantic_validator_version": "extraction-v3-located-quote",
        "quote_check_version": QUOTE_CHECK_VERSION,
    }


def extraction_task_fingerprint(config: WorkflowConfig, pair: dict, article_hash: str, article_text: str) -> str:
    return fingerprint(extraction_fingerprint_basis(config, pair, article_hash, article_text))


def legacy_extraction_fingerprint(basis: dict, *, context_window: int, output_token_cap: int,
                                  minimum_output_tokens: int, context_safety_margin: int) -> str:
    """The 0.2.x/0.3.0 fingerprint: the basis plus the budget settings in force when the task ran."""
    return fingerprint({**basis, "context_window": context_window, "output_token_cap": output_token_cap,
                        "minimum_output_tokens": minimum_output_tokens, "context_safety_margin": context_safety_margin})


def failed_task_status(ledger: TaskLedger, key: str) -> str:
    """"exceeds_context" when the last attempt found the article longer than the model context, else "failed"."""
    meta = ledger.last_attempt_metadata(TASK_TYPE, key)
    return EXCEEDS_CONTEXT if meta.get("error_type") == "ContextOverflowError" else "failed"


def finished_tasks_with_changed_inputs(*, config: WorkflowConfig, pairs_path: str | Path, ledger: TaskLedger) -> list[str]:
    """Succeeded extractions in scope that would be re-run because their fingerprint changed. No LLM calls."""
    changed: list[str] = []
    pairs = sorted(iter_study_pairs(pairs_path), key=lambda p: p["pmcid"])
    cached: tuple[str, dict, str] | None = None  # one article in memory at a time
    for pair in pairs:
        key = task_key(pair)
        try:
            rec = ledger.get(TASK_TYPE, key)
        except KeyError:
            continue
        if rec.state != "succeeded" or not rec.output_path or not Path(rec.output_path).exists():
            continue
        if cached is None or cached[0] != pair["pmcid"]:
            article, article_hash = _load_article(ledger, pair["pmcid"])
            cached = (pair["pmcid"], article, article_hash)
        _, article, article_hash = cached
        if extraction_task_fingerprint(config, pair, article_hash, article["article_text"]) != rec.input_fingerprint:
            changed.append(key)
    return changed


def _run_one(
    *, pair: dict, config: WorkflowConfig, ledger: TaskLedger, artifacts: ArtifactStore, client: SGLangClient
) -> str:
    """Returns "succeeded", "failed" or "exceeds_context" (the article does not fit the model context)."""
    article, article_hash = _load_article(ledger, pair["pmcid"])
    key = task_key(pair)
    fp = extraction_task_fingerprint(config, pair, article_hash, article["article_text"])
    rec = ledger.ensure(TASK_TYPE, key, fp)
    if rec.state == "succeeded" and rec.output_path and Path(rec.output_path).exists():
        return "succeeded"
    if rec.state == "failed" and rec.attempts >= config.llm.extraction.max_attempts:
        return failed_task_status(ledger, key)

    while True:
        rec = ledger.get(TASK_TYPE, key)
        if rec.state == "succeeded":
            return "succeeded"
        if rec.state == "failed" and rec.attempts >= config.llm.extraction.max_attempts:
            return failed_task_status(ledger, key)
        claimed = ledger.claim(TASK_TYPE, key)
        if claimed is None:
            return "succeeded" if ledger.get(TASK_TYPE, key).state == "succeeded" else "failed"
        attempt_no = claimed.attempts

        # Re-render cleanly from immutable task inputs on every attempt.
        prompt, _ = render_extraction_prompt(
            rsid=pair["rsid"], topic=pair["target_trait"], article_text=article["article_text"],
            topic_definition=topic_definitions(config).get(pair["target_id"]),
        )
        prompt_hash = sha256_text(prompt)
        messages = [{"role": "user", "content": prompt}]
        attempt_dir = f"extraction/attempts/{pair['target_id']}/{pair['rsid']}/{pair['pmcid']}"
        raw_path = artifacts.path(f"{attempt_dir}/attempt_{attempt_no:02d}.txt")
        error_path = artifacts.path(f"{attempt_dir}/attempt_{attempt_no:02d}.error.json")
        parse_method = None
        metadata = {"pmcid": pair["pmcid"], "article_hash": article_hash, "prompt_hash": prompt_hash}
        try:
            input_tokens, max_tokens = client.extraction_max_tokens(messages)
            metadata.update({"input_tokens": input_tokens, "requested_max_tokens": max_tokens})
            result = client.complete_once(
                messages=messages,
                max_tokens=max_tokens,
                input_tokens=input_tokens,
                response_schema=StudyExtraction.model_json_schema(),
                extra_request_body=config.llm.request_body_for("extraction"),
            )
            metadata.update({"finish_reason": result.finish_reason, "response_usage": result.response_json.get("usage")})
            raw_path.write_text(result.content, encoding="utf-8")
            parsed, parse_method = validate_model(result.content, StudyExtraction)
            validate_extraction_semantics(parsed, rsid=pair["rsid"], topic=pair["target_trait"])
            # Store article text as the quote, or null; never re-run a whole extraction over the quote alone.
            quote_check = verify_quote(parsed.association_assessment.main_result_quote, article["article_text"])
            if quote_check.quote != parsed.association_assessment.main_result_quote:
                parsed = parsed.model_copy(update={"association_assessment": parsed.association_assessment.model_copy(
                    update={"main_result_quote": quote_check.quote})})
            metadata["quote_status"] = quote_check.status
            payload = {
                "target_id": pair["target_id"],
                "target_trait": pair["target_trait"],
                "rsid": pair["rsid"],
                "pmcid": pair["pmcid"],
                "article": {
                    "title": article.get("title", ""),
                    "journal": article.get("journal", ""),
                    "year": article.get("year", ""),
                    "pmid": article.get("pmid", ""),
                    "parser_version": article.get("parser_version", ""),
                    "source_xml_sha256": article.get("source_xml_sha256", ""),
                },
                "review": parsed.model_dump(mode="json"),
                "quote_check": quote_check.to_dict(),
            }
            out_path, out_hash = artifacts.write_json(
                f"extraction/raw/{pair['target_id']}/{pair['rsid']}/{pair['pmcid']}.json", payload
            )
            ledger.succeed(
                TASK_TYPE, key,
                output_path=str(out_path), output_sha256=out_hash,
                prompt_hash=prompt_hash, raw_response_path=str(raw_path), parse_method=parse_method,
                request_metadata=metadata,
            )
            error_path.unlink(missing_ok=True)
            return "succeeded"
        except Exception as exc:
            if not raw_path.exists():
                raw_path.write_text("", encoding="utf-8")
            details = exc.details if isinstance(exc, ModelOutputError) else []
            if isinstance(exc, IncompleteCompletionError):
                metadata.update(exc.metadata())
                if exc.content:
                    raw_path.write_text(exc.content, encoding="utf-8")
            metadata["error_type"] = type(exc).__name__
            metadata["failed_check"] = failed_check(exc)
            if isinstance(exc, ContextOverflowError) and exc.input_tokens is not None:
                metadata.update({"input_tokens": exc.input_tokens, "context_window": config.llm.context_window})
            error_payload = {
                "error_type": type(exc).__name__,
                "error": str(exc),
                "validation_errors": details,
                "prompt_hash": prompt_hash,
                "attempt": attempt_no,
                "metadata": metadata,
            }
            error_path.write_text(json.dumps(error_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            # Context overflow is deterministic for this prompt/config, so model retries cannot fix it.
            terminal = isinstance(exc, ContextOverflowError) or attempt_no >= config.llm.extraction.max_attempts
            ledger.fail(
                TASK_TYPE, key, str(exc), terminal=terminal,
                prompt_hash=prompt_hash, raw_response_path=str(raw_path), parse_method=parse_method,
                validation_errors=details, request_metadata=metadata,
            )
            log.warning("extraction %s attempt %s failed: %s", key, attempt_no, exc)
            if isinstance(exc, ContextOverflowError):
                return EXCEEDS_CONTEXT
            if terminal:
                return "failed"


def run_study_extraction(
    *,
    config: WorkflowConfig,
    pairs_path: str | Path,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
    client: SGLangClient,
    retry_failed: bool = False,
) -> dict:
    if retry_failed:
        n = ledger.reset_failed(TASK_TYPE)
        if n:
            log.warning("retry-failed: reset %d failed extraction tasks", n)
    total = parquet_num_rows(pairs_path)
    counts = {"succeeded": 0, "failed": 0, EXCEEDS_CONTEXT: 0}
    too_long: list[dict] = []
    processed = 0
    for key, status in bounded_thread_map(
        lambda pair: (task_key(pair), _run_one(pair=pair, config=config, ledger=ledger, artifacts=artifacts, client=client)),
        iter_study_pairs(pairs_path),
        max_workers=config.llm.extraction.concurrency,
    ):
        processed += 1
        counts[status] += 1
        if status == EXCEEDS_CONTEXT:
            meta = ledger.last_attempt_metadata(TASK_TYPE, key)
            too_long.append({"task_key": key, "input_tokens": meta.get("input_tokens"),
                             "context_window": meta.get("context_window", config.llm.context_window)})
        if processed % 10 == 0 or processed == total:
            log.info("study extraction progress: %d/%d tasks", processed, total)
    # Articles longer than the model context cannot be extracted with any output budget; they are excluded (and
    # retried cheaply on the next run, in case the context window grows), not counted as failures.
    artifacts.write_json("extraction/exceeds_context.json", {
        "note": "Prompt (article) longer than the model context window; excluded from Output 2. No LLM call was made.",
        "tasks": sorted(too_long, key=lambda r: r["task_key"]),
    })
    if too_long:
        log.warning("%d extraction tasks exceed the model context and are excluded (extraction/exceeds_context.json)",
                    len(too_long))
    return {"tasks": total, **counts}
