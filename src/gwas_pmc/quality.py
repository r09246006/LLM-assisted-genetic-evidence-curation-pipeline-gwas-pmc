"""Quality-control statistics: how many model answers and records pass each check, and what the vote decided.

Everything is recomputed from the ledger and the stage artifacts (no extra state), so the numbers always describe
the current outputs. Written to report/quality.json and the "Quality controls" section of report/metrics.md.

Three groups:
- answer checks   every model attempt behind the current results, per LLM stage, as a funnel over
                  token_budget -> transport -> complete_answer -> json -> schema -> semantic (ANSWER_CHECKS);
- classification  the 2-of-3 vote: labels by number of votes, kept/discarded, run-to-run agreement, and what the
                  vote changed in Output 1 compared with using run 1 alone (before expert decisions);
- evidence        record-level acceptance of (target, rsID, article) tasks: scope exclusions, context overflow,
                  quote location, the three deterministic filter conditions and the allele check.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from gwas_pmc.llm.parsing import ANSWER_CHECKS
from gwas_pmc.parquet_io import iter_parquet_rows
from gwas_pmc.state import ArtifactStore, TaskLedger

# Attempts recorded before 0.4.0 carry no failed_check tag; infer it from the error type or message.
_LEGACY = (
    ("ContextOverflowError", "token_budget"), ("leaves only", "token_budget"),
    ("LlmTransportError", "transport"), ("IncompleteCompletionError", "complete_answer"),
    ("not parseable JSON", "json"), ("failed schema validation", "schema"),
    ("classification", "semantic"), ("extraction rsid", "semantic"), ("extraction topic", "semantic"),
    ("notes_for_human_reviewer", "semantic"), ("main_result_quote", "semantic"),
)


def _check_of(row) -> str:
    meta = json.loads(row["request_metadata_json"] or "{}")
    if meta.get("failed_check"):
        return meta["failed_check"]
    text = f"{meta.get('error_type', '')} {row['error'] or ''}"
    return next((check for needle, check in _LEGACY if needle in text), "other")


def answer_checks(ledger: TaskLedger, task_type: str, keys: set[str] | None = None) -> dict | None:
    """Funnel of model-answer checks over the attempts behind the current results.

    ``keys`` limits it to the current tasks (batch plan, extraction scope); archived history is never included.
    """
    with ledger.connect() as conn:
        attempts = conn.execute(
            "SELECT task_key, attempt_no, success, error, request_metadata_json FROM attempts "
            "WHERE task_type=? AND ended_at IS NOT NULL", (task_type,)).fetchall()
        tasks = conn.execute("SELECT task_key, state FROM tasks WHERE task_type=?", (task_type,)).fetchall()
    if keys is not None:
        attempts = [a for a in attempts if a["task_key"] in keys]
        tasks = [t for t in tasks if t["task_key"] in keys]
    if not attempts:
        return None
    failed = Counter(_check_of(a) for a in attempts if not a["success"])
    reached = len(attempts) - failed.get("other", 0)
    checks = []
    for check in ANSWER_CHECKS:
        n_failed = failed.get(check, 0)
        checks.append({"check": check, "evaluated": reached, "failed": n_failed,
                       "pass_rate": round(1 - n_failed / reached, 4) if reached else None})
        reached -= n_failed
    first_try = {a["task_key"] for a in attempts if a["success"] and a["attempt_no"] == 1}
    states = Counter(t["state"] for t in tasks)
    return {
        "attempts": len(attempts),
        "accepted_answers": sum(1 for a in attempts if a["success"]),
        "failed_other": failed.get("other", 0),  # infrastructure errors before any check (e.g. tokenizer loading)
        "checks": checks,
        "tasks": {"total": len(tasks), "succeeded": states.get("succeeded", 0),
                  "succeeded_first_attempt": len(first_try),
                  "succeeded_after_retry": states.get("succeeded", 0) - len(first_try),
                  "not_succeeded": len(tasks) - states.get("succeeded", 0)},
    }


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def classification_quality(root: Path) -> dict | None:
    votes_summary = _load(root / "classification" / "votes_summary.json")
    if votes_summary is None:
        return None
    out = {"vote": votes_summary}
    votes_path, assoc = root / "classification" / "votes.parquet", root / "gwas" / "associations.parquet"
    if votes_path.exists() and assoc.exists():
        kept, run1 = defaultdict(set), defaultdict(set)
        for r in iter_parquet_rows(votes_path, columns=["disease_trait", "target_id", "kept", "confidences"]):
            if r["kept"]:
                kept[r["disease_trait"]].add(r["target_id"])
            if r["confidences"][0] is not None:
                run1[r["disease_trait"]].add(r["target_id"])
        voted, single = set(), set()
        for row in iter_parquet_rows(assoc, columns=["rsid", "disease_trait"]):
            voted.update((t, row["rsid"]) for t in kept.get(row["disease_trait"], ()))
            single.update((t, row["rsid"]) for t in run1.get(row["disease_trait"], ()))
        out["output1_effect_before_expert_review"] = {
            "target_rsid_pairs_voted": len(voted), "target_rsid_pairs_run1_only": len(single),
            "pairs_added_by_vote": len(voted - single), "pairs_removed_by_vote": len(single - voted),
            "rsids_voted": len({r for _, r in voted}), "rsids_run1_only": len({r for _, r in single}),
        }
    selection = _load(root / "snp_sets" / "selection.json")
    if selection:
        out["expert_decisions"] = selection.get("counts")
    return out


def evidence_quality(root: Path) -> dict | None:
    scope = _load(root / "extraction" / "study_scope.json")
    if scope is None:
        return None
    ex = scope.get("excluded", {})
    steps = [("candidate tasks", scope["candidate_tasks"])]
    remaining = scope["candidate_tasks"]
    for reason, label in (("not_in_output1", "pair still in Output 1"), ("document_unavailable", "article available"),
                          ("rsid_not_in_article", "parsed article mentions the rsID"),
                          ("rsid_cap", "rsID within the per-target cap"), ("per_pair_cap", "article within the per-pair cap")):
        remaining -= ex.get(reason, 0)
        steps.append((label, remaining))
    too_long = _load(root / "extraction" / "exceeds_context.json")
    if too_long is not None:
        remaining -= len(too_long.get("tasks", []))
        steps.append(("article fits the model context", remaining))
    out: dict = {"scope_funnel": [{"step": s, "tasks": n} for s, n in steps]}
    decisions = root / "filter" / "decisions.parquet"
    if decisions.exists():
        rows = list(iter_parquet_rows(decisions))
        rel = [r for r in rows if r["status_relevant"]]
        sub = [r for r in rel if r["variant_type_substitution"]]
        out["filter_funnel"] = [
            {"step": "extracted (schema and semantic checks passed)", "tasks": len(rows)},
            {"step": "status = relevant", "tasks": len(rel)},
            {"step": "+ variant type = substitution", "tasks": len(sub)},
            {"step": "+ at least one allele reported (kept)", "tasks": sum(r["kept"] for r in rows)},
        ]
    review = root / "review" / "evidence_review.csv"
    if review.exists():
        rows = list(csv.DictReader(review.open(encoding="utf-8")))
        out["quote_status"] = dict(Counter(r.get("quote_status") or "n/a" for r in rows).most_common())
        out["kept_allele_check"] = dict(Counter(r["allele_check"] for r in rows if r["kept"] == "yes").most_common())
    return out


def current_task_keys(root: Path) -> dict[str, set[str] | None]:
    """Task keys behind the current outputs, per task type (None = unknown, count everything).

    trait_classification  every run's batches in classification/batch_plan.json
    pmc_search_pair       pairs in pmc/search_summary.parquet
    pmc_fetch, pmc_parse  PMCIDs in pmc/pairs.parquet
    study_extraction      tasks in extraction/study_pairs.parquet
    """
    from gwas_pmc.classification.runner import replicate_batch_key

    keys: dict[str, set[str] | None] = {"trait_classification": None, "study_extraction": None, "pmc_search_pair": None,
                                        "pmc_fetch": None, "pmc_parse": None}
    summary = root / "pmc" / "search_summary.parquet"
    if summary.exists():
        keys["pmc_search_pair"] = {f"{r['target_id']}:{r['rsid']}" for r in iter_parquet_rows(summary, columns=["target_id", "rsid"])}
    pairs = root / "pmc" / "pairs.parquet"
    if pairs.exists():
        keys["pmc_fetch"] = keys["pmc_parse"] = {r["pmcid"] for r in iter_parquet_rows(pairs, columns=["pmcid"])}
    plan = _load(root / "classification" / "batch_plan.json")
    if plan is not None:
        runs = plan.get("replicates") or [{"replicate": 1, "batches": plan.get("batches", [])}]  # pre-0.4.0 plan
        keys["trait_classification"] = {replicate_batch_key(b, run["replicate"]) for run in runs for b in run["batches"]}
    scope = root / "extraction" / "study_pairs.parquet"
    if scope.exists():
        keys["study_extraction"] = {f"{r['target_id']}:{r['rsid']}:{r['pmcid']}"
                                    for r in iter_parquet_rows(scope, columns=["target_id", "rsid", "pmcid"])}
    return keys


def build_quality(*, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    root = artifacts.root
    out: dict = {"answer_checks": {}}
    keys = current_task_keys(root)
    for stage, task_type in (("classification", "trait_classification"), ("extraction", "study_extraction")):
        stats = answer_checks(ledger, task_type, keys[task_type])
        if stats:
            out["answer_checks"][stage] = stats
    for name, value in (("classification", classification_quality(root)), ("evidence", evidence_quality(root))):
        if value:
            out[name] = value
    return out


def _pct(x) -> str:
    return "–" if x is None else f"{x:.1%}"


def render_quality(q: dict) -> list[str]:
    lines = ["## Quality controls", ""]
    ac = q.get("answer_checks") or {}
    if ac:
        stages = list(ac)
        lines += ["**Model answer checks** (attempts behind the current results; a failed attempt is retried):", "",
                  "| check | " + " | ".join(f"{s}: evaluated / failed / pass" for s in stages) + " |",
                  "|---|" + "---:|" * len(stages)]
        for i, check in enumerate(ANSWER_CHECKS):
            cells = []
            for s in stages:
                c = ac[s]["checks"][i]
                cells.append(f"{c['evaluated']:,} / {c['failed']:,} / {_pct(c['pass_rate'])}")
            lines.append(f"| {check} | " + " | ".join(cells) + " |")
        lines.append("| tasks succeeded (first attempt / after retry / not) | " + " | ".join(
            f"{ac[s]['tasks']['succeeded_first_attempt']:,} / {ac[s]['tasks']['succeeded_after_retry']:,} / "
            f"{ac[s]['tasks']['not_succeeded']:,}" for s in stages) + " |")
        lines.append("")
    c = q.get("classification")
    if c:
        v = c["vote"]
        lines += [f"**Classification vote** ({v['replicates']} runs, kept with ≥ {v['min_votes']} votes):", "",
                  "| | labels |", "|---|---:|", f"| proposed by ≥ 1 run | {v['labels_proposed']:,} |"]
        lines += [f"| {k}/{v['replicates']} votes | {n:,} |" for k, n in v["labels_by_votes"].items()]
        lines += [f"| kept | {v['labels_kept']:,} |", f"| discarded (analysis only) | {v['labels_discarded']:,} |", "",
                  (f"Traits with the same target set in every run: {v['traits_identical_in_all_runs']:,} of "
                   f"{v['traits_with_any_proposal']:,} traits that any run matched."), ""]
        e = c.get("output1_effect_before_expert_review")
        if e:
            lines += [(f"Output 1 before expert review: {e['target_rsid_pairs_voted']:,} target–rsID pairs with the vote "
                       f"vs {e['target_rsid_pairs_run1_only']:,} from run 1 alone ({e['pairs_added_by_vote']:,} added, "
                       f"{e['pairs_removed_by_vote']:,} removed)."), ""]
    ev = q.get("evidence")
    if ev:
        lines += ["**Evidence acceptance** ((target, rsID, article) tasks):", "", "| step | tasks |", "|---|---:|"]
        lines += [f"| {s['step']} | {s['tasks']:,} |" for s in ev["scope_funnel"] + ev.get("filter_funnel", [])]
        lines.append("")
        if ev.get("quote_status"):
            lines += ["**Quote located in the article:** " + ", ".join(f"{k} {n:,}" for k, n in ev["quote_status"].items()), ""]
        if ev.get("kept_allele_check"):
            lines += ["**Allele check (kept):** " + ", ".join(f"{k} {n:,}" for k, n in ev["kept_allele_check"].items()), ""]
    return lines
