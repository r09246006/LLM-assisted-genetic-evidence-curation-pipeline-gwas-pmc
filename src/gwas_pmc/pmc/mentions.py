"""Does the article we would send to the LLM actually mention the rsID?

PMC full-text search can match an rsID in text the parser removes (the reference list) or in material that is not in
the article XML (supplementary files). Such a task costs a full extraction call to come back as ``status: none``.
After parsing, every candidate (rsID, PMCID) is checked against the parsed article text — the exact text extraction
uses — and the count is written to ``pmc/rsid_mentions.parquet``. Extraction scope excludes tasks with zero mentions.

A mention is the rsID as a whole token, case-insensitive, optionally with one space after "rs":
``rs7903146``, ``RS7903146`` and ``rs 7903146`` match; ``rs79031460`` and ``chrs7903146`` do not.
"""
from __future__ import annotations

import json
import logging
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from gwas_pmc.parquet_io import iter_parquet_rows, write_parquet_rows
from gwas_pmc.pmc.parser import PARSER_VERSION
from gwas_pmc.state import ArtifactStore, TaskLedger

log = logging.getLogger(__name__)
PARSE = "pmc_parse"
MENTIONS_PATH = "pmc/rsid_mentions.parquet"
MENTION_RULE_VERSION = "rsid-token-v1"


@lru_cache(maxsize=65536)
def rsid_pattern(rsid: str) -> re.Pattern:
    digits = rsid[2:] if rsid[:2].lower() == "rs" else rsid
    return re.compile(r"(?<![A-Za-z0-9])rs[  ]?" + re.escape(digits) + r"(?![0-9])", re.IGNORECASE)


def count_rsid_mentions(text: str, rsid: str) -> int:
    return sum(1 for _ in rsid_pattern(rsid).finditer(text))


def _parsed_tasks(ledger: TaskLedger) -> dict[str, tuple[str, str]]:
    with ledger.connect() as conn:
        rows = conn.execute(
            "SELECT task_key, output_path, output_sha256 FROM tasks WHERE task_type=? AND state='succeeded'", (PARSE,)
        ).fetchall()
    return {r["task_key"]: (r["output_path"], r["output_sha256"] or "") for r in rows if r["output_path"]}


def write_rsid_mentions(*, pairs_path: str | Path, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    """Count rsID mentions for every candidate (rsID, PMCID) in the parsed article text.

    Counts from an earlier run are reused when the parsed text (sha256), parser and rule are unchanged.
    """
    import pyarrow as pa

    wanted: dict[str, set[str]] = defaultdict(set)
    for r in iter_parquet_rows(pairs_path, columns=["rsid", "pmcid"]):
        wanted[r["pmcid"]].add(r["rsid"])
    parsed = _parsed_tasks(ledger)

    previous: dict[tuple[str, str, str], int] = {}
    path = artifacts.path(MENTIONS_PATH)
    if path.exists():
        for r in iter_parquet_rows(path):
            if r.get("parser_version") == PARSER_VERSION and r.get("rule_version") == MENTION_RULE_VERSION:
                previous[(r["pmcid"], r["parsed_sha256"], r["rsid"])] = r["rsid_mentions"]

    rows: list[dict] = []
    read = reused = 0
    for i, pmcid in enumerate(sorted(wanted), 1):
        if pmcid not in parsed:
            continue  # unavailable document; excluded from scope for that reason
        out_path, digest = parsed[pmcid]
        rsids = sorted(wanted[pmcid], key=lambda x: int(x[2:]) if x[2:].isdigit() else 0)
        if all((pmcid, digest, rsid) in previous for rsid in rsids):
            counts = {rsid: previous[(pmcid, digest, rsid)] for rsid in rsids}
            reused += 1
        else:
            text = json.loads(Path(out_path).read_text(encoding="utf-8"))["article_text"]
            counts = {rsid: count_rsid_mentions(text, rsid) for rsid in rsids}
            read += 1
        rows.extend({"rsid": rsid, "pmcid": pmcid, "rsid_mentions": n, "parsed_sha256": digest,
                     "parser_version": PARSER_VERSION, "rule_version": MENTION_RULE_VERSION}
                    for rsid, n in counts.items())
        if i % 2000 == 0:
            log.info("rsID mention check: %d/%d articles", i, len(wanted))

    schema = pa.schema([("rsid", pa.string()), ("pmcid", pa.string()), ("rsid_mentions", pa.int64()),
                        ("parsed_sha256", pa.string()), ("parser_version", pa.string()), ("rule_version", pa.string())])
    write_parquet_rows(path, schema=schema, rows=rows)
    mentioned = sum(1 for r in rows if r["rsid_mentions"] > 0)
    return {"rsid_article_pairs_checked": len(rows), "mentioning_rsid": mentioned, "not_mentioning_rsid": len(rows) - mentioned,
            "articles_read": read, "articles_reused": reused, "rule_version": MENTION_RULE_VERSION}


def load_rsid_mentions(artifacts: ArtifactStore) -> dict[tuple[str, str], int]:
    """(rsID, PMCID) -> mention count for the current parser; raises if the check has not been run for it."""
    path = artifacts.path(MENTIONS_PATH)
    if not path.exists():
        raise RuntimeError("rsID mention check is missing (pmc/rsid_mentions.parquet); run `gwas-pmc pmc` first")
    out: dict[tuple[str, str], int] = {}
    for r in iter_parquet_rows(path, columns=["rsid", "pmcid", "rsid_mentions", "parser_version"]):
        if r["parser_version"] != PARSER_VERSION:
            raise RuntimeError(f"rsID mention check was made with parser {r['parser_version']!r}, current is "
                               f"{PARSER_VERSION!r}; run `gwas-pmc pmc` first (re-parses cached XML, no downloads)")
        out[(r["rsid"], r["pmcid"])] = r["rsid_mentions"]
    return out
