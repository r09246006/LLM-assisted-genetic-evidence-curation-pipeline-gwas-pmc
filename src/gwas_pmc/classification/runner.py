from __future__ import annotations

import json
import logging
from pathlib import Path

from gwas_pmc.config import CONFIDENCE_RANK, WorkflowConfig
from gwas_pmc.llm.client import ContextOverflowError, IncompleteCompletionError, SGLangClient
from gwas_pmc.llm.parsing import ModelOutputError, failed_check, validate_classification_semantics, validate_model
from gwas_pmc.prompt_templates import batch_item_ids, render_classification_prompt, target_map
from gwas_pmc.schemas.classification import SCHEMA_VERSION, TraitClassificationBatch
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import bounded_thread_map, fingerprint, sha256_text

log = logging.getLogger(__name__)

TASK_TYPE = "trait_classification"


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for classification artifacts") from exc
    return pa, pq


def load_traits(path: str | Path) -> list[str]:
    _, pq = _require_pyarrow()
    table = pq.read_table(path, columns=["disease_trait"])
    return sorted(set(str(x) for x in table.column("disease_trait").to_pylist()))


def stable_batches(items: list[str], batch_size: int) -> list[list[str]]:
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def token_safe_batches(*, items: list[str], config: WorkflowConfig, client: SGLangClient) -> list[list[str]]:
    """Deterministically split nominal batches until prompt + output budget fits context."""
    planned: list[list[str]] = []
    queue = list(stable_batches(items, config.llm.classification.batch_size))
    while queue:
        batch = queue.pop(0)
        prompt, _ = render_classification_prompt(config.input.target_traits, batch)
        input_tokens = client.count_chat_tokens([{"role": "user", "content": prompt}])
        available = config.llm.context_window - input_tokens - config.llm.classification.context_safety_margin
        if available >= config.llm.classification.output_token_cap:
            planned.append(batch)
            continue
        if len(batch) == 1:
            raise RuntimeError(
                f"classification prompt for one GWAS trait exceeds configured context window: {batch[0]!r}"
            )
        midpoint = len(batch) // 2
        queue.insert(0, batch[midpoint:])
        queue.insert(0, batch[:midpoint])
    return planned


def _drop_echoed_trait_text(obj):
    """Tolerate a model that echoes the input's ``gwas_trait`` next to the id; the id alone is authoritative."""
    if isinstance(obj, dict) and isinstance(obj.get("items"), list):
        for item in obj["items"]:
            if isinstance(item, dict):
                item.pop("gwas_trait", None)
    return obj


def _batch_key(batch: list[str]) -> str:
    return fingerprint(batch)[:24]


def replicate_order(traits: list[str], replicate: int) -> list[str]:
    """Trait order for one classification run.

    Run 1 is alphabetical (the original single run). Run r > 1 sorts traits by sha256("replicate-r" + trait): a
    shuffle that is random-looking but reproducible from the trait text alone, with no random-number generator, so
    every trait lands in a different batch, at a different position, next to different traits.
    """
    if replicate == 1:
        return sorted(traits)
    return sorted(traits, key=lambda t: (sha256_text(f"replicate-{replicate}\n{t}"), t))


def replicate_batch_key(batch: list[str], replicate: int) -> str:
    # Run 1 keeps the pre-voting key so its finished batches are reused as they are.
    return _batch_key(batch) if replicate == 1 else f"r{replicate}-{_batch_key(batch)}"


def classification_task_fingerprint(config: WorkflowConfig, batch: list[str], replicate: int = 1) -> str:
    prompt, prompt_version_hash = render_classification_prompt(config.input.target_traits, batch)
    schema = TraitClassificationBatch.model_json_schema()
    return fingerprint({
        "batch": batch,
        # Only what the prompt sees: editing a PMC search_term must not re-screen 25k traits.
        "targets": [{k: t[k] for k in ("target_id", "target_trait", "definition")} for t in target_map(config.input.target_traits)],
        "model": config.llm.model,
        "model_revision": config.llm.model_revision,
        "tokenizer": config.llm.tokenizer,
        "tokenizer_revision": config.llm.tokenizer_revision,
        "temperature": config.llm.temperature,
        "separate_reasoning": config.llm.separate_reasoning,
        "extra_request_body": config.llm.request_body_for("classification"),
        "use_json_schema_response_format": config.llm.use_json_schema_response_format,
        "output_token_cap": config.llm.classification.output_token_cap,
        "context_safety_margin": config.llm.classification.context_safety_margin,
        "prompt_version_hash": prompt_version_hash,
        "prompt_hash": sha256_text(prompt),
        "schema": schema,
        "schema_version": SCHEMA_VERSION,
        "semantic_validator_version": "classification-v2-ids",
        # Run 1 keeps the pre-voting fingerprint (reused); later runs are separate tasks over their own batches.
        **({"replicate": replicate} if replicate > 1 else {}),
    })


def _run_batch(
    *,
    config: WorkflowConfig,
    batch: list[str],
    replicate: int,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
    client: SGLangClient,
) -> bool:
    key = replicate_batch_key(batch, replicate)
    fp = classification_task_fingerprint(config, batch, replicate)
    record = ledger.ensure(TASK_TYPE, key, fp)
    if record.state == "succeeded" and record.output_path and Path(record.output_path).exists():
        return True
    if record.state == "failed" and record.attempts >= config.llm.classification.max_attempts:
        return False

    target_ids = {x["target_id"] for x in target_map(config.input.target_traits)}
    item_ids = batch_item_ids(len(batch))
    while True:
        current = ledger.get(TASK_TYPE, key)
        if current.state == "succeeded":
            return True
        if current.attempts >= config.llm.classification.max_attempts and current.state == "failed":
            return False
        claimed = ledger.claim(TASK_TYPE, key)
        if claimed is None:
            return ledger.get(TASK_TYPE, key).state == "succeeded"
        attempt_no = claimed.attempts

        # Reconstruct from immutable task inputs for every model attempt. No prior response/error is appended.
        prompt, _ = render_classification_prompt(config.input.target_traits, batch)
        prompt_hash = sha256_text(prompt)
        messages = [{"role": "user", "content": prompt}]
        raw_path = artifacts.path(f"classification/attempts/{key}/attempt_{attempt_no:02d}.txt")
        parse_method = None
        metadata = {"batch_size": len(batch), "prompt_hash": prompt_hash, "replicate": replicate}
        try:
            input_tokens = client.count_chat_tokens(messages)
            available = config.llm.context_window - input_tokens - config.llm.classification.context_safety_margin
            max_tokens = min(config.llm.classification.output_token_cap, available)
            if max_tokens < 256:
                raise ContextOverflowError(f"classification prompt leaves only {available} output tokens",
                                           input_tokens=input_tokens)
            metadata.update({"input_tokens": input_tokens, "requested_max_tokens": max_tokens})
            result = client.complete_once(
                messages=messages,
                max_tokens=max_tokens,
                input_tokens=input_tokens,
                response_schema=TraitClassificationBatch.model_json_schema(),
                extra_request_body=config.llm.request_body_for("classification"),
            )
            metadata.update({
                "finish_reason": result.finish_reason,
                "response_usage": result.response_json.get("usage"),
            })
            raw_path.write_text(result.content, encoding="utf-8")
            parsed, parse_method = validate_model(result.content, TraitClassificationBatch, preprocess=_drop_echoed_trait_text)
            validate_classification_semantics(parsed, item_ids, target_ids)
            # Persist with the exact trait strings re-attached deterministically from the batch plan.
            by_id = dict(zip(item_ids, batch))
            output_path, output_hash = artifacts.write_json(
                f"classification/batches/{key}.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "replicate": replicate,
                    "items": [
                        {"id": item.id, "gwas_trait": by_id[item.id], "matches": [m.model_dump(mode="json") for m in item.matches]}
                        for item in parsed.items
                    ],
                },
            )
            ledger.succeed(
                TASK_TYPE,
                key,
                output_path=str(output_path),
                output_sha256=output_hash,
                prompt_hash=prompt_hash,
                raw_response_path=str(raw_path),
                parse_method=parse_method,
                request_metadata=metadata,
            )
            return True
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
            terminal = attempt_no >= config.llm.classification.max_attempts
            ledger.fail(
                TASK_TYPE,
                key,
                str(exc),
                terminal=terminal,
                prompt_hash=prompt_hash,
                raw_response_path=str(raw_path),
                parse_method=parse_method,
                validation_errors=details,
                request_metadata=metadata,
            )
            log.warning("classification batch %s attempt %s failed: %s", key, attempt_no, exc)
            if terminal:
                return False


def _load_replicate_answers(*, plans: dict[int, list[list[str]]], ledger: TaskLedger) -> tuple[dict, dict]:
    """trait -> replicate -> {target_id: match}, and trait -> replicate -> batch key. Checked against the plans."""
    answers: dict[str, dict[int, dict[str, dict]]] = {}
    batch_of: dict[str, dict[int, str]] = {}
    for replicate, batches in plans.items():
        for batch in batches:
            key = replicate_batch_key(batch, replicate)
            task = ledger.get(TASK_TYPE, key)
            if task.state != "succeeded" or not task.output_path:
                raise RuntimeError(f"classification is incomplete: run {replicate} batch {key} is {task.state}")
            data = json.loads(Path(task.output_path).read_text(encoding="utf-8"))
            if data.get("schema_version") != SCHEMA_VERSION:
                raise RuntimeError(f"classification batch {key} has unexpected schema version {data.get('schema_version')!r}")
            by_id = dict(zip(batch_item_ids(len(batch)), batch))
            for item in data["items"]:
                # Never trust the stored string over the batch plan: the plan is the immutable task input.
                trait = by_id[item["id"]]
                if item["gwas_trait"] != trait:
                    raise RuntimeError(f"classification batch {key} item {item['id']} does not match its batch plan")
                answers.setdefault(trait, {})[replicate] = {m["target_id"]: m for m in item["matches"]}
                batch_of.setdefault(trait, {})[replicate] = key
    return answers, batch_of


def materialize_classification_results(
    *, config: WorkflowConfig, plans: dict[int, list[list[str]]], ledger: TaskLedger, artifacts: ArtifactStore
) -> tuple[Path, dict]:
    """Count votes per (trait, target) label across runs.

    classification/votes.parquet  every label proposed by at least one run, with each run's answer (analysis and
                                  provenance only);
    classification/results.parquet  labels with >= min_votes (the only input to Output 1); traits without a kept
                                  label get one row with target_id = null.
    """
    pa, pq = _require_pyarrow()
    replicates = sorted(plans)
    min_votes = config.llm.classification.min_votes
    answers, batch_of = _load_replicate_answers(plans=plans, ledger=ledger)
    vote_rows: list[dict] = []
    result_rows: list[dict] = []
    for trait in sorted(answers):
        runs = answers[trait]
        if sorted(runs) != replicates:
            raise RuntimeError(f"classification of {trait!r} is missing runs {sorted(set(replicates) - set(runs))}")
        kept_any = False
        for target_id in sorted({t for r in replicates for t in runs[r]}):
            proposals = [runs[r].get(target_id) for r in replicates]
            votes = sum(m is not None for m in proposals)
            kept = votes >= min_votes
            vote_rows.append({
                "disease_trait": trait,
                "target_id": target_id,
                "votes": votes,
                "kept": kept,
                "confidences": [m["confidence"] if m else None for m in proposals],
                "rationales": [m["rationale"] if m else None for m in proposals],
                "batch_keys": [batch_of[trait][r] for r in replicates],
            })
            if kept:
                kept_any = True
                agreeing = [m for m in proposals if m is not None]
                result_rows.append({
                    "disease_trait": trait,
                    "target_id": target_id,
                    # Lowest confidence among the runs that proposed the label; rationale of the first such run.
                    "confidence": min((m["confidence"] for m in agreeing), key=lambda c: CONFIDENCE_RANK[c]),
                    "rationale": agreeing[0]["rationale"],
                    "votes": votes,
                })
        if not kept_any:
            result_rows.append({"disease_trait": trait, "target_id": None, "confidence": None, "rationale": None, "votes": None})

    votes_schema = pa.schema([
        ("disease_trait", pa.string()), ("target_id", pa.string()), ("votes", pa.int64()), ("kept", pa.bool_()),
        ("confidences", pa.list_(pa.string())), ("rationales", pa.list_(pa.string())), ("batch_keys", pa.list_(pa.string())),
    ])
    results_schema = pa.schema([
        ("disease_trait", pa.string()), ("target_id", pa.string()), ("confidence", pa.string()),
        ("rationale", pa.string()), ("votes", pa.int64()),
    ])
    for name, schema, rows in (("votes", votes_schema, vote_rows), ("results", results_schema, result_rows)):
        path = artifacts.path(f"classification/{name}.parquet")
        tmp = path.with_suffix(path.suffix + ".tmp")
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), tmp, compression="zstd")
        tmp.replace(path)
    summary = vote_summary(answers=answers, vote_rows=vote_rows, replicates=replicates, min_votes=min_votes)
    artifacts.write_json("classification/votes_summary.json", summary)
    return artifacts.path("classification/results.parquet"), summary


def vote_summary(*, answers: dict, vote_rows: list[dict], replicates: list[int], min_votes: int) -> dict:
    """Agreement statistics. A label is a (trait, target) pair proposed by at least one run."""
    from collections import Counter

    def block(rows: list[dict]) -> dict:
        hist = Counter(r["votes"] for r in rows)
        return {"labels_proposed": len(rows), "labels_kept": sum(r["kept"] for r in rows),
                "labels_discarded": sum(not r["kept"] for r in rows),
                "labels_by_votes": {str(v): hist.get(v, 0) for v in range(len(replicates), 0, -1)}}

    traits_with_proposal = [t for t, runs in answers.items() if any(runs[r] for r in replicates)]
    identical = [t for t in traits_with_proposal if len({frozenset(answers[t][r]) for r in replicates}) == 1]
    first = replicates[0]
    run1_labels = {(r["disease_trait"], r["target_id"]) for r in vote_rows if r["confidences"][0] is not None}
    kept_labels = {(r["disease_trait"], r["target_id"]) for r in vote_rows if r["kept"]}
    return {
        "replicates": len(replicates),
        "min_votes": min_votes,
        "traits": len(answers),
        "traits_with_any_proposal": len(traits_with_proposal),
        "traits_with_kept_label": len({t for t, _ in kept_labels}),
        # Same target set in every run, among traits that at least one run matched to something.
        "traits_identical_in_all_runs": len(identical),
        **block(vote_rows),
        "by_target": {tid: block([r for r in vote_rows if r["target_id"] == tid])
                      for tid in sorted({r["target_id"] for r in vote_rows})},
        # What the vote changed compared with using run 1 alone.
        f"vs_run{first}_only": {"run_labels": len(run1_labels), "kept_not_in_run": len(kept_labels - run1_labels),
                                "run_labels_discarded": len(run1_labels - kept_labels)},
    }


def run_trait_classification(
    *,
    config: WorkflowConfig,
    traits_path: str | Path,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
    client: SGLangClient,
    retry_failed: bool = False,
) -> dict:
    traits = load_traits(traits_path)
    replicates = list(range(1, config.llm.classification.replicates + 1))
    plans = {r: token_safe_batches(items=replicate_order(traits, r), config=config, client=client) for r in replicates}
    artifacts.write_json("classification/batch_plan.json", {
        "order": "run 1: alphabetical; run r > 1: traits sorted by sha256('replicate-r' + newline + trait)",
        "replicates": [{"replicate": r, "batches": plans[r]} for r in replicates],
    })
    jobs = [(r, batch) for r in replicates for batch in plans[r]]
    for r, batch in jobs:
        ledger.ensure(TASK_TYPE, replicate_batch_key(batch, r), classification_task_fingerprint(config, batch, r))
    if retry_failed:
        reset = ledger.reset_failed(TASK_TYPE)
        if reset:
            log.warning("retry-failed: reset %d terminally failed classification batches", reset)

    succeeded = 0
    processed = 0
    for ok in bounded_thread_map(
        lambda job: _run_batch(config=config, batch=job[1], replicate=job[0], ledger=ledger, artifacts=artifacts,
                               client=client),
        jobs,
        max_workers=config.llm.classification.concurrency,
    ):
        processed += 1
        succeeded += int(ok)
        if processed % 25 == 0 or processed == len(jobs):
            log.info("trait classification progress: %d/%d batches", processed, len(jobs))

    failed = len(jobs) - succeeded
    result_path, votes = None, None
    if failed == 0:
        result_path, votes = materialize_classification_results(config=config, plans=plans, ledger=ledger,
                                                                artifacts=artifacts)
    return {
        "gwas_traits": len(traits),
        "replicates": len(replicates),
        "batches": len(jobs),
        "batches_per_run": [len(plans[r]) for r in replicates],
        "succeeded": succeeded,
        "failed": failed,
        "results_path": str(result_path) if result_path else None,
        "votes": votes,
    }
