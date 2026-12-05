"""Evidence scope: which (target, rsID, PMCID) triples are sent to LLM extraction, and what that costs.

Candidates come from one PMC search per (target, rsID): '<search_term> AND rsID', <= 30 hits. Extraction is the
expensive step (one long-context LLM call per triple), so the set actually extracted is chosen here,
deterministically and in this order, with every exclusion counted:

0. not_in_output1        - the (target, rsID) pair is no longer in Output 1 (pmc ran on an older Output 1);
1. document_unavailable  - NCBI did not deliver a parseable article;
2. rsid_not_in_article   - the parsed article text (what the LLM would read) never mentions the rsID;
3. rsid_cap              - only the N best-replicated rsIDs per target (snp_sets.max_rsids_per_target_for_evidence);
4. per_pair_cap          - at most N articles per (target, rsID), newest PMCID first (evidence.max_articles_per_pair).
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.parquet_io import iter_parquet_rows, write_parquet_rows
from gwas_pmc.pmc.mentions import MENTION_RULE_VERSION, load_rsid_mentions
from gwas_pmc.state import ArtifactStore, TaskLedger

PARSE = "pmc_parse"
CANDIDATE_COLUMNS = ["target_id", "target_trait", "rsid", "pmcid"]


def _available_pmcids(ledger: TaskLedger) -> set[str]:
    with ledger.connect() as conn:
        return {r["task_key"] for r in conn.execute("SELECT task_key FROM tasks WHERE task_type=? AND state='succeeded'", (PARSE,))}


def _rsid_rank(snp_sets_path: Path) -> dict[tuple[str, str], tuple]:
    rank = {}
    for r in iter_parquet_rows(snp_sets_path, columns=["target_id", "rsid", "n_target_supporting_studies", "n_supporting_rows"]):
        rank[(r["target_id"], r["rsid"])] = (-r["n_target_supporting_studies"], -r["n_supporting_rows"], int(r["rsid"][2:]))
    return rank


def current_candidates(*, pairs_path: Path, snp_sets_path: Path, max_rsids_per_target: int | None,
                       artifacts: ArtifactStore) -> tuple[list[dict], int]:
    """PMC candidates restricted to the current Output 1, after checking that `pmc` searched every pair it needs.

    Returns (rows, number of rows dropped because their pair left Output 1). Raises if Output 1 has pairs that the
    current settings would search but `pmc` never did (Output 1 changed, `pmc` not re-run).
    """
    from gwas_pmc.pmc.runner import load_pairs

    output1 = {(r["target_id"], r["rsid"]) for r in iter_parquet_rows(snp_sets_path, columns=["target_id", "rsid"])}
    needed = {(p["target_id"], p["rsid"]) for p in load_pairs(snp_sets_path, max_rsids_per_target=max_rsids_per_target)}
    summary = artifacts.path("pmc/search_summary.parquet")
    searched = {(r["target_id"], r["rsid"]) for r in iter_parquet_rows(summary, columns=["target_id", "rsid"])} \
        if summary.exists() else set()
    missing = needed - searched
    if missing:
        example = min(missing)
        raise RuntimeError(f"Output 1 has {len(missing):,} (target, rsID) pairs that `pmc` has not searched (e.g. "
                           f"{example[0]} × {example[1]}); run `gwas-pmc pmc` first (finished searches are reused)")
    rows = list(iter_parquet_rows(pairs_path, columns=CANDIDATE_COLUMNS))
    kept = [r for r in rows if (r["target_id"], r["rsid"]) in output1]
    return kept, len(rows) - len(kept)


def _pmc_number(pmcid: str) -> int:
    return int(pmcid[3:]) if pmcid[3:].isdigit() else 0


def eligible_rows(rows: list[dict], *, available: set[str], mentions: dict[tuple[str, str], int]) -> tuple[list[dict], Counter]:
    """Steps 1-2: candidates whose article is available and mentions the rsID (adds ``rsid_mentions``)."""
    excluded: Counter = Counter()
    out = []
    for r in rows:
        if r["pmcid"] not in available:
            excluded["document_unavailable"] += 1
            continue
        n = mentions.get((r["rsid"], r["pmcid"]), 0)
        if n == 0:
            excluded["rsid_not_in_article"] += 1
            continue
        out.append({**r, "rsid_mentions": n})
    return out, excluded


def capped_rows(rows: list[dict], *, rank: dict, max_articles_per_pair: int | None,
                max_rsids_per_target: int | None) -> tuple[list[dict], Counter]:
    """Steps 3-4 on eligible rows. rsIDs are ranked among those that still have an eligible article."""
    excluded: Counter = Counter()
    by_pair: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_pair.setdefault((r["target_id"], r["rsid"]), []).append(r)
    if max_rsids_per_target is not None:
        per_target: dict[str, list] = {}
        for key in by_pair:
            per_target.setdefault(key[0], []).append(key)
        keep_pairs = set()
        for keys in per_target.values():
            keys.sort(key=lambda k: rank.get(k, (0, 0, 0)))
            keep_pairs.update(keys[:max_rsids_per_target])
        for key in list(by_pair):
            if key not in keep_pairs:
                excluded["rsid_cap"] += len(by_pair.pop(key))
    kept: list[dict] = []
    for key in sorted(by_pair):
        items = sorted(by_pair[key], key=lambda r: -_pmc_number(r["pmcid"]))
        if max_articles_per_pair is not None and len(items) > max_articles_per_pair:
            excluded["per_pair_cap"] += len(items) - max_articles_per_pair
            items = items[:max_articles_per_pair]
        kept.extend(items)
    return kept, excluded


def scoped_rows(rows: list[dict], *, available: set[str], mentions: dict[tuple[str, str], int], rank: dict,
                max_articles_per_pair: int | None, max_rsids_per_target: int | None) -> tuple[list[dict], Counter]:
    """All four steps. Returns kept rows and exclusion counts."""
    eligible, excluded = eligible_rows(rows, available=available, mentions=mentions)
    kept, capped = capped_rows(eligible, rank=rank, max_articles_per_pair=max_articles_per_pair,
                               max_rsids_per_target=max_rsids_per_target)
    return kept, excluded + capped


def select_study_pairs(*, config: WorkflowConfig, pairs_path: Path, snp_sets_path: Path, ledger: TaskLedger,
                       artifacts: ArtifactStore) -> tuple[Path, dict]:
    import pyarrow as pa

    rows, stale = current_candidates(pairs_path=pairs_path, snp_sets_path=snp_sets_path, artifacts=artifacts,
                                     max_rsids_per_target=config.snp_sets.max_rsids_per_target_for_evidence)
    kept, excluded = scoped_rows(
        rows, available=_available_pmcids(ledger), mentions=load_rsid_mentions(artifacts), rank=_rsid_rank(snp_sets_path),
        max_articles_per_pair=config.evidence.max_articles_per_pair,
        max_rsids_per_target=config.snp_sets.max_rsids_per_target_for_evidence,
    )
    if stale:
        excluded["not_in_output1"] = stale
    schema = pa.schema([("target_id", pa.string()), ("target_trait", pa.string()), ("rsid", pa.string()),
                        ("pmcid", pa.string()), ("rsid_mentions", pa.int64())])
    path = artifacts.path("extraction/study_pairs.parquet")
    write_parquet_rows(path, schema=schema, rows=kept)
    by_target = Counter(r["target_trait"] for r in kept)
    summary = {
        "candidate_tasks": len(rows) + stale,
        "tasks_in_scope": len(kept),
        "excluded": dict(sorted(excluded.items())),
        "unique_pmcids_in_scope": len({r["pmcid"] for r in kept}),
        "pairs_with_articles_in_scope": len({(r["target_id"], r["rsid"]) for r in kept}),
        "tasks_by_target": dict(sorted(by_target.items())),
        "settings": {
            "rsid_mention_rule": MENTION_RULE_VERSION,
            "max_articles_per_pair": config.evidence.max_articles_per_pair,
            "max_rsids_per_target_for_evidence": config.snp_sets.max_rsids_per_target_for_evidence,
        },
    }
    artifacts.write_json("extraction/study_scope.json", summary)
    return path, summary


PLAN_PER_PAIR = (None, 5, 3)
PLAN_RSID_CAPS = (None, 500, 200, 100, 50)


def plan_scopes(*, pairs_path: Path, snp_sets_path: Path, ledger: TaskLedger, artifacts: ArtifactStore,
                tasks_per_hour: float | None, max_rsids_searched: int | None = None) -> dict:
    """Task counts (and hours, when throughput is known) for a grid of cap settings."""
    rows, stale = current_candidates(pairs_path=pairs_path, snp_sets_path=snp_sets_path, artifacts=artifacts,
                                     max_rsids_per_target=None if max_rsids_searched is None else max_rsids_searched)
    available = _available_pmcids(ledger)
    eligible, excluded = eligible_rows(rows, available=available, mentions=load_rsid_mentions(artifacts))
    if stale:
        excluded["not_in_output1"] = stale
    rank = _rsid_rank(snp_sets_path)
    grid = []
    for cap in PLAN_RSID_CAPS:
        row = {"max_rsids_per_target": cap, "cells": []}
        for per_pair in PLAN_PER_PAIR:
            kept, _ = capped_rows(eligible, rank=rank, max_articles_per_pair=per_pair, max_rsids_per_target=cap)
            cell = {"max_articles_per_pair": per_pair, "tasks": len(kept), "unique_pmcids": len({r["pmcid"] for r in kept})}
            if tasks_per_hour:
                cell["hours"] = round(len(kept) / tasks_per_hour, 1)
            row["cells"].append(cell)
        grid.append(row)
    return {
        "candidate_tasks": len(rows) + stale,
        "candidate_pairs": len({(r["target_id"], r["rsid"]) for r in rows}),
        "excluded_before_caps": dict(sorted(excluded.items())),
        "eligible_tasks": len(eligible),
        "eligible_pairs": len({(r["target_id"], r["rsid"]) for r in eligible}),
        "documents_available": len(available),
        "tasks_per_hour": tasks_per_hour,
        "grid": grid,
    }


def render_plan(plan: dict) -> str:
    cols = ["all articles" if c is None else f"≤{c} per pair" for c in PLAN_PER_PAIR]
    tph = plan["tasks_per_hour"]
    ex = plan["excluded_before_caps"]
    lines = ["# Extraction plan", "",
             (f"Candidate (target, rsID, article) tasks from `<search_term> AND rsID` searches: {plan['candidate_tasks']:,} "
              f"({plan['candidate_pairs']:,} target–rsID pairs with at least one hit)."), "",
             *([f"- excluded, pair no longer in Output 1: {ex['not_in_output1']:,}"] if ex.get("not_in_output1") else []),
             f"- excluded, article unavailable: {ex.get('document_unavailable', 0):,}",
             f"- excluded, parsed article text does not mention the rsID: {ex.get('rsid_not_in_article', 0):,}",
             f"- **eligible: {plan['eligible_tasks']:,} tasks** ({plan['eligible_pairs']:,} pairs)", "",
             "Measured throughput: " + (f"{tph:,.0f} extractions per hour (from this run's ledger)." if tph else
                                       "none yet — run a small calibration batch, then re-run `gwas-pmc plan`."), "",
             "Eligible tasks after the caps (hours at the measured throughput):", "",
             "| rsIDs per target | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for row in plan["grid"]:
        cap = "all" if row["max_rsids_per_target"] is None else f"top {row['max_rsids_per_target']}"
        cells = []
        for c in row["cells"]:
            cells.append(f"{c['tasks']:,}" + (f" ({c['hours']:,.0f} h)" if "hours" in c else ""))
        lines.append(f"| {cap} | " + " | ".join(cells) + " |")
    lines += ["", ("Rows: `snp_sets.max_rsids_per_target_for_evidence` (rsIDs ranked by supporting GWAS studies for the "
                   "target). Columns: `evidence.max_articles_per_pair` (newest PMCID first). Finished extractions are "
                   "reused when the scope grows.")]
    return "\n".join(lines) + "\n"
