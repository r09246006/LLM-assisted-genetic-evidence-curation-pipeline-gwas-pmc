from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import requests

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.pmc.client import NcbiClient, SearchResult, is_permanent_http, redact
from gwas_pmc.pmc.parser import PARSER_VERSION, parse_pmc_xml
from gwas_pmc.parquet_io import iter_parquet_rows, parquet_num_rows, write_parquet_rows
from gwas_pmc.prompt_templates import target_map
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import atomic_write_bytes, atomic_write_json, bounded_thread_map, fingerprint, sha256_file

log = logging.getLogger(__name__)
PERMANENT_ERROR_RE = re.compile(r"^4(?!08|29)\d\d Client Error")
# One search per (target, rsID): '<search_term> AND rsID'. (0.2.x also ran an rsID-only search,
# task type "pmc_search_rsid"; those ledger rows are ignored.)
SEARCH_PAIR = "pmc_search_pair"
FETCH = "pmc_fetch"
PARSE = "pmc_parse"


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for PMC stage artifacts") from exc
    return pa, pq


def load_pairs(snp_sets_path: str | Path, *, max_rsids_per_target: int | None = None) -> list[dict]:
    """Target x rsID pairs for evidence curation, optionally capped to the best-replicated rsIDs per target."""
    _, pq = _require_pyarrow()
    table = pq.read_table(
        snp_sets_path,
        columns=["target_id", "target_trait", "rsid", "n_target_supporting_studies", "n_supporting_rows"],
    )
    rows = table.to_pylist()
    if max_rsids_per_target is not None:
        by_target: dict[str, list[dict]] = {}
        for r in rows:
            by_target.setdefault(r["target_id"], []).append(r)
        rows = []
        for items in by_target.values():
            items.sort(key=lambda r: (-r["n_target_supporting_studies"], -r["n_supporting_rows"], int(r["rsid"][2:])))
            rows.extend(items[:max_rsids_per_target])
    pairs = [{"target_id": r["target_id"], "target_trait": r["target_trait"], "rsid": r["rsid"]} for r in rows]
    return sorted(pairs, key=lambda x: (x["target_id"], x["rsid"]))


def _search_fingerprint(config: WorkflowConfig, *, query: str, kind: str) -> str:
    return fingerprint({
        "kind": kind,
        "query": query,
        "db": "pmc",
        "limit": config.ncbi.search_result_limit,
        "page_size": config.ncbi.search_page_size,
        "base_url": config.ncbi.base_url,
        "tool": config.ncbi.tool,
    })


def _run_search_task(
    *,
    task_type: str,
    task_key: str,
    query: str,
    output_rel: str,
    config: WorkflowConfig,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
    client: NcbiClient,
) -> bool:
    fp = _search_fingerprint(config, query=query, kind=task_type)
    rec = ledger.ensure(task_type, task_key, fp)
    if rec.state == "succeeded" and rec.output_path and Path(rec.output_path).exists():
        return True
    if rec.state == "failed" and rec.attempts >= config.ncbi.max_attempts:
        return False
    while True:
        rec = ledger.get(task_type, task_key)
        if rec.state == "succeeded":
            return True
        if rec.state == "failed" and rec.attempts >= config.ncbi.max_attempts:
            return False
        claimed = ledger.claim(task_type, task_key)
        if claimed is None:
            return ledger.get(task_type, task_key).state == "succeeded"
        try:
            result = client.search_pmc(query, limit=config.ncbi.search_result_limit)
            payload = {
                "query": result.query,
                "pmcids": result.pmcids,
                "total_count": result.total_count,
                "returned_count": result.returned_count,
                "limit": result.limit,
                "truncated": result.truncated,
            }
            path, digest = artifacts.write_json(output_rel, payload)
            ledger.succeed(
                task_type, task_key, output_path=str(path), output_sha256=digest,
                request_metadata={
                    "query": query,
                    "total_count": result.total_count,
                    "returned_count": result.returned_count,
                    "limit": result.limit,
                    "truncated": result.truncated,
                },
            )
            return True
        except Exception as exc:
            permanent_http = isinstance(exc, requests.HTTPError) and exc.response is not None and 400 <= exc.response.status_code < 500 and exc.response.status_code not in {408, 429}
            terminal = permanent_http or claimed.attempts >= config.ncbi.max_attempts
            ledger.fail(task_type, task_key, redact(exc), terminal=terminal, request_metadata={"query": query})
            log.warning("PMC search %s %s failed: %s", task_type, task_key, redact(exc))
            if terminal:
                return False


def pair_query(search_term: str, rsid: str) -> str:
    term = search_term.strip()
    # Parenthesise multi-word/boolean clauses so "a OR b AND rs1" cannot bind unexpectedly.
    if " " in term and not (term.startswith("(") and term.endswith(")")):
        term = f"({term})"
    return f"{term} AND {rsid}"


def run_pmc_searches(
    *,
    config: WorkflowConfig,
    snp_sets_path: str | Path,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
    client: NcbiClient,
    retry_failed: bool = False,
) -> dict:
    cap = config.snp_sets.max_rsids_per_target_for_evidence
    pairs = load_pairs(snp_sets_path, max_rsids_per_target=cap)
    artifacts.write_json("pmc/evidence_scope.json", {
        "max_rsids_per_target_for_evidence": cap,
        "pairs": len(pairs),
        "rsids_by_target": {tid: sorted(p["rsid"] for p in pairs if p["target_id"] == tid)
                            for tid in sorted({p["target_id"] for p in pairs})},
    })
    search_terms = {t["target_id"]: t["search_term"] for t in target_map(config.input.target_traits)}
    if retry_failed:
        n = ledger.reset_failed(SEARCH_PAIR)
        if n:
            log.warning("retry-failed: reset %d failed %s tasks", n, SEARCH_PAIR)

    jobs: list[tuple] = []
    for p in pairs:
        query = pair_query(search_terms[p["target_id"]], p["rsid"])
        key = f"{p['target_id']}:{p['rsid']}"
        jobs.append((SEARCH_PAIR, key, query, f"pmc/search/pairs/{p['target_id']}/{p['rsid']}.json"))

    def search_worker(job):
        t, k, q, o = job
        return _run_search_task(
            task_type=t, task_key=k, query=q, output_rel=o,
            config=config, ledger=ledger, artifacts=artifacts, client=client,
        )

    succeeded = 0
    processed = 0
    for ok in bounded_thread_map(search_worker, jobs, max_workers=config.ncbi.concurrency):
        processed += 1
        succeeded += int(ok)
        if processed % 100 == 0 or processed == len(jobs):
            log.info("PMC search progress: %d/%d tasks", processed, len(jobs))

    failed = len(jobs) - succeeded
    pairs_path = None
    if failed == 0:
        pairs_path = materialize_search_results(config=config, pairs=pairs, ledger=ledger, artifacts=artifacts)
    return {
        "target_rsid_pairs": len(pairs),
        "evidence_cap_per_target": cap,
        "search_tasks": len(jobs),
        "succeeded": succeeded,
        "failed": failed,
        "pairs_path": str(pairs_path) if pairs_path else None,
    }


def materialize_search_results(*, config: WorkflowConfig, pairs: list[dict], ledger: TaskLedger, artifacts: ArtifactStore) -> Path:
    """Candidate (target, rsID, PMCID) tasks from the pair searches, plus one search summary row per pair."""
    pa, _ = _require_pyarrow()

    def load_search(pair: dict) -> dict:
        task = ledger.get(SEARCH_PAIR, f"{pair['target_id']}:{pair['rsid']}")
        if task.state != "succeeded":
            raise RuntimeError(f"PMC search incomplete for {pair['target_id']} × {pair['rsid']}")
        return json.loads(Path(task.output_path).read_text(encoding="utf-8"))

    def pair_rows():
        for pair in pairs:
            data = load_search(pair)
            for pmcid in sorted(set(data["pmcids"]), key=lambda x: int(x[3:]) if x[3:].isdigit() else x):
                yield {
                    "target_id": pair["target_id"],
                    "target_trait": pair["target_trait"],
                    "rsid": pair["rsid"],
                    "pmcid": pmcid,
                    "search_total": data["total_count"],
                    "search_returned": data["returned_count"],
                    "search_truncated": data["truncated"],
                }

    def summary_rows():
        for pair in pairs:
            data = load_search(pair)
            yield {
                "target_id": pair["target_id"],
                "target_trait": pair["target_trait"],
                "rsid": pair["rsid"],
                "query": data["query"],
                "search_total": data["total_count"],
                "search_returned": data["returned_count"],
                "search_truncated": data["truncated"],
            }

    pair_schema = pa.schema([
        ("target_id", pa.string()), ("target_trait", pa.string()), ("rsid", pa.string()), ("pmcid", pa.string()),
        ("search_total", pa.int64()), ("search_returned", pa.int64()), ("search_truncated", pa.bool_()),
    ])
    summary_schema = pa.schema([
        ("target_id", pa.string()), ("target_trait", pa.string()), ("rsid", pa.string()), ("query", pa.string()),
        ("search_total", pa.int64()), ("search_returned", pa.int64()), ("search_truncated", pa.bool_()),
    ])
    summary_path = artifacts.path("pmc/search_summary.parquet")
    write_parquet_rows(summary_path, schema=summary_schema, rows=summary_rows())
    path = artifacts.path("pmc/pairs.parquet")
    write_parquet_rows(path, schema=pair_schema, rows=pair_rows())
    return path


def _fetch_fingerprint(config: WorkflowConfig, pmcid: str) -> str:
    return fingerprint({"pmcid": pmcid, "db": "pmc", "base_url": config.ncbi.base_url, "tool": config.ncbi.tool, "refresh_cached_documents": config.ncbi.refresh_cached_documents})


def _run_fetch(
    *, pmcid: str, config: WorkflowConfig, ledger: TaskLedger, cache_dir: Path, client: NcbiClient
) -> bool:
    fp = _fetch_fingerprint(config, pmcid)
    rec = ledger.ensure(FETCH, pmcid, fp)
    xml_path = cache_dir / "pmc" / "xml" / f"{pmcid}.xml"
    meta_path = cache_dir / "pmc" / "xml" / f"{pmcid}.meta.json"
    if rec.state == "succeeded" and rec.output_path and Path(rec.output_path).exists():
        return True
    if rec.state == "failed" and rec.attempts >= config.ncbi.max_attempts:
        return False

    while True:
        rec = ledger.get(FETCH, pmcid)
        if rec.state == "succeeded":
            return True
        if rec.state == "failed" and rec.attempts >= config.ncbi.max_attempts:
            return False
        claimed = ledger.claim(FETCH, pmcid)
        if claimed is None:
            return ledger.get(FETCH, pmcid).state == "succeeded"
        try:
            cache_hit = xml_path.exists() and not config.ncbi.refresh_cached_documents
            if cache_hit:
                # Parse now as a cheap integrity/identifier check before trusting the cache.
                xml_bytes = xml_path.read_bytes()
                parse_pmc_xml(xml_bytes, expected_pmcid=pmcid)
            else:
                xml_bytes = client.fetch_pmc_xml(pmcid)
                parse_pmc_xml(xml_bytes, expected_pmcid=pmcid)
                atomic_write_bytes(xml_path, xml_bytes)
                atomic_write_json(meta_path, {
                    "pmcid": pmcid,
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "sha256": sha256_file(xml_path),
                    "base_url": config.ncbi.base_url,
                })
            digest = sha256_file(xml_path)
            ledger.succeed(
                FETCH, pmcid, output_path=str(xml_path), output_sha256=digest,
                request_metadata={"cache_hit": cache_hit, "refreshed": not cache_hit},
            )
            return True
        except Exception as exc:
            # Permanent = the document itself is unavailable (HTTP 4xx from EFetch, empty or unparseable
            # article XML). Retrying cannot help; the article is excluded from extraction with a reason.
            permanent = is_permanent_http(exc) or isinstance(exc, (ValueError, ET.ParseError))
            terminal = permanent or claimed.attempts >= config.ncbi.max_attempts
            status = getattr(getattr(exc, "response", None), "status_code", None)
            ledger.fail(FETCH, pmcid, redact(exc), terminal=terminal,
                        request_metadata={"permanent": permanent, "http_status": status, "error_type": type(exc).__name__})
            log.warning("PMC fetch %s failed%s: %s", pmcid, " (document unavailable)" if permanent else "", redact(exc))
            if terminal:
                return False


def _run_parse(*, pmcid: str, ledger: TaskLedger, cache_dir: Path) -> bool:
    fetch = ledger.get(FETCH, pmcid)
    if fetch.state != "succeeded" or not fetch.output_path:
        return False
    xml_path = Path(fetch.output_path)
    xml_hash = sha256_file(xml_path)
    fp = fingerprint({"pmcid": pmcid, "xml_sha256": xml_hash, "parser_version": PARSER_VERSION})
    rec = ledger.ensure(PARSE, pmcid, fp)
    parsed_path = cache_dir / "pmc" / "parsed" / f"{pmcid}.{PARSER_VERSION}.json"
    if rec.state == "succeeded" and rec.output_path and Path(rec.output_path).exists():
        return True
    claimed = ledger.claim(PARSE, pmcid)
    if claimed is None:
        return ledger.get(PARSE, pmcid).state == "succeeded"
    try:
        parsed = parse_pmc_xml(xml_path.read_bytes(), expected_pmcid=pmcid)
        payload = parsed.to_dict() | {"source_xml_sha256": xml_hash}
        atomic_write_json(parsed_path, payload)
        digest = sha256_file(parsed_path)
        ledger.succeed(PARSE, pmcid, output_path=str(parsed_path), output_sha256=digest,
                       request_metadata={"parser_version": PARSER_VERSION, "source_xml_sha256": xml_hash})
        return True
    except Exception as exc:
        ledger.fail(PARSE, pmcid, redact(exc), terminal=True, request_metadata={"permanent": True, "error_type": type(exc).__name__})
        log.warning("PMC parse %s failed (document unavailable): %s", pmcid, redact(exc))
        return False


def fetch_and_parse_documents(
    *,
    config: WorkflowConfig,
    pairs_path: str | Path,
    ledger: TaskLedger,
    cache_dir: str | Path,
    client: NcbiClient,
    retry_failed: bool = False,
) -> dict:
    if retry_failed:
        for task_type in (FETCH, PARSE):
            n = ledger.reset_failed(task_type)
            if n:
                log.warning("retry-failed: reset %d failed %s tasks", n, task_type)
    pmcid_set = {row["pmcid"] for row in iter_parquet_rows(pairs_path, columns=["pmcid"])}
    pmcids = sorted(pmcid_set, key=lambda x: int(x[3:]) if x[3:].isdigit() else x)
    cache = Path(cache_dir)

    fetched = 0
    processed = 0
    for ok in bounded_thread_map(
        lambda pmcid: _run_fetch(pmcid=pmcid, config=config, ledger=ledger, cache_dir=cache, client=client),
        pmcids,
        max_workers=config.ncbi.concurrency,
    ):
        processed += 1
        fetched += int(ok)
        if processed % 100 == 0 or processed == len(pmcids):
            log.info("PMC fetch progress: %d/%d documents", processed, len(pmcids))

    parsed = 0
    for idx, pmcid in enumerate(pmcids, start=1):
        if ledger.get(FETCH, pmcid).state == "succeeded":
            parsed += int(_run_parse(pmcid=pmcid, ledger=ledger, cache_dir=cache))
        if idx % 100 == 0 or idx == len(pmcids):
            log.info("PMC parse progress: %d/%d documents", idx, len(pmcids))

    # Split non-parsed documents into "unavailable" (permanent, excluded with a reason) and "failed"
    # (transient errors that exhausted retries; these block the stage until retried).
    unavailable, failed = [], []
    for pmcid in pmcids:
        if _has_task(ledger, PARSE, pmcid) and ledger.get(PARSE, pmcid).state == "succeeded":
            continue
        item = None
        for task_type in (FETCH, PARSE):
            if not _has_task(ledger, task_type, pmcid):
                continue
            rec = ledger.get(task_type, pmcid)
            if rec.state != "failed":
                continue
            meta = ledger.last_attempt_metadata(task_type, pmcid)
            permanent = meta.get("permanent")
            if permanent is None:  # ledgers written before failure metadata existed
                permanent = task_type == PARSE or bool(PERMANENT_ERROR_RE.match(rec.last_error or ""))
            item = {"pmcid": pmcid, "stage": task_type, "error": redact(rec.last_error or ""),
                    "http_status": meta.get("http_status"), "permanent": bool(permanent)}
            break
        if item is None:
            item = {"pmcid": pmcid, "stage": "not_attempted", "error": "document was not fetched", "http_status": None,
                    "permanent": False}
        (unavailable if item.pop("permanent") else failed).append(item)
    pairs_by_pmcid: dict[str, int] = {}
    if unavailable:
        wanted = {u["pmcid"] for u in unavailable}
        for row in iter_parquet_rows(pairs_path, columns=["pmcid"]):
            if row["pmcid"] in wanted:
                pairs_by_pmcid[row["pmcid"]] = pairs_by_pmcid.get(row["pmcid"], 0) + 1
        for u in unavailable:
            u["target_rsid_pairs_affected"] = pairs_by_pmcid.get(u["pmcid"], 0)
    return {
        "documents": len(pmcids),
        "fetched": fetched,
        "parsed": parsed,
        "unavailable": len(unavailable),
        "failed": len(failed),
        "unavailable_documents": unavailable,
        "failed_documents": failed,
    }


def _has_task(ledger: TaskLedger, task_type: str, key: str) -> bool:
    try:
        ledger.get(task_type, key)
        return True
    except KeyError:
        return False
