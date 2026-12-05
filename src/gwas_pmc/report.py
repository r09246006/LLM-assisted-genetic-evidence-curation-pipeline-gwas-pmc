"""Run report: one place for the numbers quoted in documentation and the blog.

Everything here is read back from run artifacts and the SQLite ledger; nothing is re-computed by hand.
Sections are optional so the report also works on partial runs.
"""
from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from datetime import datetime
from pathlib import Path

from gwas_pmc.parquet_io import iter_parquet_rows, parquet_num_rows
from gwas_pmc.quality import build_quality, current_task_keys, render_quality
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import atomic_write_text

LLM_TASKS = ("trait_classification", "study_extraction")


def _ts(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value else None


def _active_seconds(intervals: list[tuple[datetime, datetime]]) -> float:
    """Length of the union of attempt intervals: robust to idle gaps between sessions (e.g. --retry-failed later)."""
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(intervals):
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                total += (cur_e - cur_s).total_seconds()
            cur_s, cur_e = s, e
        elif e > cur_e:
            cur_e = e
    if cur_e is not None:
        total += (cur_e - cur_s).total_seconds()
    return total


def task_stats(ledger: TaskLedger, task_type: str, keys: set[str] | None = None) -> dict | None:
    """Task and attempt statistics. With ``keys`` (the tasks behind the current outputs) only those tasks and their
    current attempts are counted, and the rest of the ledger is summarised under ``history``; without, everything."""
    cols = "task_key, attempt_no, started_at, ended_at, success, parse_method, error, request_metadata_json"
    with ledger.connect() as conn:
        tasks = conn.execute(
            "SELECT task_key, state FROM tasks WHERE task_type=?", (task_type,)
        ).fetchall()
        if not tasks:
            return None
        current = conn.execute(f"SELECT {cols} FROM attempts WHERE task_type=?", (task_type,)).fetchall()
        archived = conn.execute(f"SELECT {cols} FROM archived_attempts WHERE task_type=?", (task_type,)).fetchall()
    history = None
    if keys is not None:
        history = {"tasks_outside_current_outputs": sum(1 for t in tasks if t["task_key"] not in keys),
                   "archived_attempts": len(archived),
                   "attempts_of_tasks_outside_current_outputs": sum(1 for a in current if a["task_key"] not in keys)}
        tasks = [t for t in tasks if t["task_key"] in keys]
        current = [a for a in current if a["task_key"] in keys]
        archived = []
        if not tasks:
            return None
    attempts = list(current) + list(archived)
    states = Counter(r["state"] for r in tasks)
    out: dict = {"tasks": len(tasks), "by_state": dict(states), "attempts": len(attempts)}
    if archived:
        out["archived_attempts"] = len(archived)
    intervals = [(_ts(a["started_at"]), _ts(a["ended_at"])) for a in attempts if a["started_at"] and a["ended_at"]]
    if intervals:
        span = (max(e for _, e in intervals) - min(s for s, _ in intervals)).total_seconds()
        active = _active_seconds(intervals)
        out["wall_clock_span_seconds"] = round(span, 1)
        out["wall_clock_seconds"] = round(active, 1)  # time with at least one attempt in flight
        out["summed_attempt_seconds"] = round(sum((e - s).total_seconds() for s, e in intervals), 1)
        succeeded = states.get("succeeded", 0)
        if active > 0:
            out["succeeded_per_hour"] = round(succeeded / active * 3600, 1)
    # First-attempt success: succeeded on attempt 1 with no archived history (resets/retries don't count).
    archived_keys = {a["task_key"] for a in archived}
    succeeded_keys = {r["task_key"] for r in tasks if r["state"] == "succeeded"}
    out["succeeded_first_attempt"] = sum(
        1 for a in current
        if a["attempt_no"] == 1 and a["success"] == 1 and a["task_key"] in succeeded_keys and a["task_key"] not in archived_keys
    )
    errors = Counter(a["error"].split(":")[0][:120] for a in attempts if a["success"] == 0 and a["error"])
    if errors:
        out["attempt_errors"] = dict(errors.most_common(8))
    parse = Counter(a["parse_method"] for a in attempts if a["success"] == 1 and a["parse_method"])
    if parse:
        out["parse_methods"] = dict(parse)
    if task_type in LLM_TASKS:
        prompt = completion = 0
        finish = Counter()
        for a in attempts:
            meta = json.loads(a["request_metadata_json"]) if a["request_metadata_json"] else {}
            usage = meta.get("response_usage") or {}
            prompt += int(usage.get("prompt_tokens") or 0)
            completion += int(usage.get("completion_tokens") or 0)
            if meta.get("finish_reason"):
                finish[meta["finish_reason"]] += 1
        out["prompt_tokens"] = prompt
        out["completion_tokens"] = completion
        if finish:
            out["finish_reasons"] = dict(finish)
        quote = Counter(
            json.loads(a["request_metadata_json"] or "{}").get("quote_status")
            for a in current if a["success"] == 1
        )
        quote.pop(None, None)
        if quote:
            out["quote_status"] = dict(quote.most_common())
        ok = sorted(
            int((json.loads(a["request_metadata_json"] or "{}").get("response_usage") or {}).get("completion_tokens") or 0)
            for a in attempts if a["success"] == 1
        )
        ok = [x for x in ok if x > 0]
        if ok:
            out["completion_tokens_per_success"] = {
                "median": statistics.median(ok), "p90": ok[int(0.9 * (len(ok) - 1))], "max": ok[-1],
                "histogram_1k": {str(k * 1000): v for k, v in sorted(Counter(x // 1000 for x in ok).items())},
            }
    if history is not None:
        out["history"] = history
    return out


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def build_report(*, work_dir: Path, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    report: dict = {"work_dir": str(work_dir), "generated_at": datetime.now().astimezone().isoformat()}

    stats = _load_json(artifacts.root / "gwas" / "stats.json")
    if stats:
        c = stats["counts"]
        report["gwas"] = {
            "catalog_member": stats.get("archive_member"),
            "association_rows_screened": c.get("total_rows"),
            "genome_wide_single_rsid_rows": c.get("prefilter_eligible_rows"),
            "qualifying_association_rows": c.get("qualifying_association_rows"),
            "qualifying_rsids": c.get("qualifying_rsids"),
            "unique_gwas_traits": c.get("unique_gwas_traits"),
            "parameters": stats.get("parameters"),
        }

    keys = current_task_keys(artifacts.root)
    classification = task_stats(ledger, "trait_classification", keys["trait_classification"])
    results = artifacts.root / "classification" / "results.parquet"
    if classification:
        if results.exists():
            rows = list(iter_parquet_rows(results))
            classification["gwas_traits_screened"] = len({r["disease_trait"] for r in rows})
            matched = Counter((r["target_id"], r["confidence"]) for r in rows if r["target_id"])
            by_target: dict[str, dict] = {}
            for (tid, conf), n in sorted(matched.items()):
                by_target.setdefault(tid, {})[conf] = n
            classification["matches_by_target_confidence"] = by_target
            classification["traits_with_any_match"] = len({r["disease_trait"] for r in rows if r["target_id"]})
        report["classification"] = classification

    targets = _load_json(artifacts.root / "snp_sets" / "targets.json")
    snp_path = artifacts.root / "snp_sets" / "snp_sets.parquet"
    if targets and snp_path.exists():
        names = {t["target_id"]: t["target_trait"] for t in targets}
        per = Counter()
        rsid_targets: dict[str, set] = {}
        for r in iter_parquet_rows(snp_path, columns=["target_id", "rsid"]):
            per[r["target_id"]] += 1
            rsid_targets.setdefault(r["rsid"], set()).add(r["target_id"])
        selection = _load_json(artifacts.root / "snp_sets" / "selection.json") or {}
        report["output1"] = {
            "rsids_by_target": {names[k]: per.get(k, 0) for k in names},
            "union_rsids": len(rsid_targets),
            "rsids_in_multiple_targets": sum(1 for v in rsid_targets.values() if len(v) > 1),
            "selection": selection,
        }

    annotation = _load_json(artifacts.root / "annotation" / "summary.json")
    if annotation:
        report["annotation"] = {
            "flank_bp": annotation["flank_bp"],
            "intergenic_policy": annotation.get("intergenic_policy"),
            "gene_intervals_available": annotation["gene_intervals_available"],
            "scope": annotation.get("scope"),
            "genome_bp": annotation["genome_bp"],
            "union": annotation["union"],
            "per_target": annotation["per_target"],
        }

    pmc: dict = {}
    for tt in ("pmc_search_pair", "pmc_fetch", "pmc_parse"):
        st = task_stats(ledger, tt, keys.get(tt))
        if st:
            pmc[tt] = st
    summary = artifacts.root / "pmc" / "search_summary.parquet"
    pairs = artifacts.root / "pmc" / "pairs.parquet"
    scope = _load_json(artifacts.root / "pmc" / "evidence_scope.json")
    if scope:
        pmc["evidence_cap_per_target"] = scope["max_rsids_per_target_for_evidence"]
        pmc["evidence_rsids_by_target"] = {k: len(v) for k, v in scope["rsids_by_target"].items()}
    if summary.exists():
        rows = list(iter_parquet_rows(summary))
        pmc["target_rsid_pairs_searched"] = len(rows)
        if rows and "search_truncated" in rows[0]:
            pmc["pair_searches_truncated"] = sum(1 for r in rows if r["search_truncated"])
            pmc["pairs_with_zero_hits"] = sum(1 for r in rows if not r["search_returned"])
    if pairs.exists():
        pmc["candidate_study_tasks"] = parquet_num_rows(pairs)
        pmc["unique_pmcids"] = len({r["pmcid"] for r in iter_parquet_rows(pairs, columns=["pmcid"])})
        pmc["study_tasks"] = pmc["candidate_study_tasks"]
        mentions_path = artifacts.root / "pmc" / "rsid_mentions.parquet"
        if mentions_path.exists():
            mentioned = {(r["rsid"], r["pmcid"]) for r in iter_parquet_rows(mentions_path, columns=["rsid", "pmcid", "rsid_mentions"])
                         if r["rsid_mentions"] > 0}
            pmc["candidate_tasks_mentioning_rsid"] = sum(
                1 for r in iter_parquet_rows(pairs, columns=["rsid", "pmcid"]) if (r["rsid"], r["pmcid"]) in mentioned)
    unavailable = _load_json(artifacts.root / "pmc" / "unavailable_documents.json")
    if unavailable is not None:
        pmc["unavailable_documents"] = len(unavailable.get("documents", []))
    ext_scope = _load_json(artifacts.root / "extraction" / "study_scope.json")
    if ext_scope:
        pmc["study_tasks"] = ext_scope["tasks_in_scope"]
        pmc["extraction_scope"] = ext_scope
    if pmc:
        report["pmc"] = pmc

    extraction = task_stats(ledger, "study_extraction", keys["study_extraction"])
    if extraction:
        too_long = _load_json(artifacts.root / "extraction" / "exceeds_context.json")
        if too_long is not None:
            extraction["exceeds_context"] = len(too_long.get("tasks", []))
        report["extraction"] = extraction

    decisions = artifacts.root / "filter" / "decisions.parquet"
    if decisions.exists():
        rows = list(iter_parquet_rows(decisions))
        report["filter"] = {
            "decisions": len(rows),
            "status_relevant": sum(r["status_relevant"] for r in rows),
            "relevant_and_substitution": sum(r["status_relevant"] and r["variant_type_substitution"] for r in rows),
            "kept": sum(r["kept"] for r in rows),
        }

    export_dir = artifacts.root / "export"
    if export_dir.exists() and targets:
        out = {}
        for t in targets:
            files = sorted(export_dir.glob(f"{t['target_id']}_*.json"))
            if not files:
                continue
            data = json.loads(files[0].read_text(encoding="utf-8"))
            out[t["target_trait"]] = {
                "rsids": len(data),
                "rsids_with_evidence": sum(1 for v in data.values() if v),
                "evidence_records": sum(len(v) for v in data.values()),
            }
        findings = export_dir / "allele_findings.jsonl"
        report["output2"] = {
            "by_target": out,
            "allele_finding_records": sum(1 for _ in findings.open(encoding="utf-8")) if findings.exists() else None,
        }
    report["distributions"] = build_distributions(artifacts=artifacts, targets=targets)
    return report


def _bins(values: list[int], edges: list[int]) -> list[dict]:
    """Ordered [{bin, count}] for [edge_i, edge_i+1) bins; the last bin is open-ended ('0', '1-5', '46+')."""
    out: list[dict] = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        label = (str(lo) if hi == lo + 1 else f"{lo}-{hi - 1}") if hi else f"{lo}+"
        out.append({"bin": label, "count": sum(1 for v in values if v >= lo and (hi is None or v < hi))})
    return out


def build_distributions(*, artifacts: ArtifactStore, targets: list[dict] | None) -> dict:
    """Distributions quoted as tables/charts in documentation. Each block is optional."""
    root = artifacts.root
    names = {t["target_id"]: t["target_trait"] for t in targets or []}
    out: dict = {}

    stats = _load_json(root / "gwas" / "stats.json")
    if stats and stats.get("rsids_by_distinct_gwas_studies"):
        hist = {int(k): v for k, v in stats["rsids_by_distinct_gwas_studies"].items()}
        values = [k for k, v in hist.items() for _ in range(v)]
        out["rsids_by_distinct_gwas_studies"] = _bins(values, [1, 2, 3, 4, 5, 10, 20, 50])
        out["rsids_by_distinct_gwas_studies_threshold"] = stats["parameters"]["min_distinct_studies_per_rsid"]

    review = root / "review" / "classification_review.csv"
    if review.exists():
        rows = list(csv.DictReader(review.open(encoding="utf-8")))
        examples: dict[str, list] = {}
        for r in rows:
            if r["in_output1"] != "yes":
                continue
            examples.setdefault(r["target_trait"], []).append(r)
        out["classification_examples"] = {
            t: [{"gwas_trait": r["gwas_trait"], "confidence": r["llm_confidence"] or "expert", "rationale": r["llm_rationale"],
                 "rsids": int(r["n_rsids"]), "gwas_studies": int(r["n_gwas_studies"])}
                for r in sorted(v, key=lambda r: -int(r["n_rsids"]))[:6]]
            for t, v in examples.items()
        }
        conf = Counter((r["target_trait"], r["llm_confidence"] or "expert") for r in rows if r["in_output1"] == "yes")
        out["matched_traits_by_confidence"] = {
            t: {c: conf.get((t, c), 0) for c in ("high", "medium", "low", "expert")} for t in names.values()
        }

    snp = root / "snp_sets" / "snp_sets.parquet"
    if snp.exists():
        by_rsid: dict[str, set] = {}
        for r in iter_parquet_rows(snp, columns=["target_id", "rsid"]):
            by_rsid.setdefault(r["rsid"], set()).add(names.get(r["target_id"], r["target_id"]))
        combos = Counter(" + ".join(sorted(v)) for v in by_rsid.values())
        out["output1_target_combinations"] = [
            {"targets": k, "rsids": v} for k, v in sorted(combos.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

    ann = _load_json(root / "annotation" / "summary.json")
    if ann and ann.get("top_genes_by_target"):
        out["top_genes_by_target"] = {names.get(k, k): v for k, v in ann["top_genes_by_target"].items()}

    pairs = root / "pmc" / "pairs.parquet"
    summary = root / "pmc" / "search_summary.parquet"
    if pairs.exists() and summary.exists():
        per_pair = Counter((r["target_id"], r["rsid"]) for r in iter_parquet_rows(pairs, columns=["target_id", "rsid"]))
        counts = [per_pair.get((r["target_id"], r["rsid"]), 0) for r in iter_parquet_rows(summary, columns=["target_id", "rsid"])]
        out["pmc_articles_per_target_variant"] = _bins(counts, [0, 1, 6, 11, 21, 31, 46])

    ev = root / "review" / "evidence_review.csv"
    if ev.exists():
        rows = list(csv.DictReader(ev.open(encoding="utf-8")))
        funnel = {}
        for t in names.values():
            rs = [r for r in rows if r["target_trait"] == t]
            rel = [r for r in rs if r["status"] == "relevant"]
            sub = [r for r in rel if r["variant_type"] == "substitution"]
            funnel[t] = {"extracted": len(rs), "relevant": len(rel), "relevant_substitution": len(sub),
                         "kept": sum(r["kept"] == "yes" for r in rs)}
        kept = [r for r in rows if r["kept"] == "yes"]
        ancestry = Counter(a for r in kept for a in r["ancestry"].split(",") if a)
        out["evidence"] = {
            "funnel_by_target": funnel,
            "status_all": dict(Counter(r["status"] for r in rows)),
            "kept_study_design": dict(Counter(r["study_design"] for r in kept).most_common()),
            "kept_ancestry_mentions": dict(ancestry.most_common()),
            "kept_suitability": dict(Counter(r["suitability_rating"] for r in kept).most_common()),
            "kept_direction": dict(Counter(r["direction_of_effect"] for r in kept).most_common()),
            "kept_allele_check": dict(Counter(r["allele_check"] for r in kept).most_common()),
            "quote_status_all": dict(Counter(r.get("quote_status") or "n/a" for r in rows).most_common()),
        }
    return out


def _fmt(n, *, pct: bool = False) -> str:
    if n is None:
        return "–"
    if pct:
        return f"{n:.2%}"
    if isinstance(n, bool):
        return str(n)
    if isinstance(n, float):
        return f"{n:,.2f}"
    return f"{n:,}" if isinstance(n, int) else str(n)


def render_markdown(report: dict) -> str:
    lines = ["# Run report", "", f"Generated {report['generated_at']} from `{report['work_dir']}`.", ""]
    funnel: list[tuple[str, object]] = []
    g = report.get("gwas")
    if g:
        funnel += [
            ("GWAS Catalog association rows screened", g["association_rows_screened"]),
            ("Genome-wide significant, single-rsID rows", g["genome_wide_single_rsid_rows"]),
            (f"rsIDs replicated in ≥{g['parameters']['min_distinct_studies_per_rsid']} GWAS studies", g["qualifying_rsids"]),
            ("Unique GWAS trait descriptions sent to LLM screening", g["unique_gwas_traits"]),
        ]
    c = report.get("classification")
    if c and "traits_with_any_match" in c:
        funnel.append(("GWAS traits matched to ≥1 target (LLM screen, majority vote)", c["traits_with_any_match"]))
    o1 = report.get("output1")
    if o1:
        funnel.append(("Output 1: target-associated rsIDs (union)", o1["union_rsids"]))
    p = report.get("pmc")
    if p and "unique_pmcids" in p:
        funnel += [("PMC articles retrieved (unique)", p["unique_pmcids"]),
                   ("Candidate target × rsID × article tasks", p["candidate_study_tasks"])]
        if "candidate_tasks_mentioning_rsid" in p:
            funnel.append(("… whose parsed article text mentions the rsID", p["candidate_tasks_mentioning_rsid"]))
        if "extraction_scope" in p:
            funnel.append(("… in extraction scope", p["study_tasks"]))
        if (report.get("extraction") or {}).get("exceeds_context"):
            funnel.append(("… excluded: article longer than the model context", report["extraction"]["exceeds_context"]))
    f = report.get("filter")
    if f:
        funnel += [("Extractions judged relevant", f["status_relevant"]), ("Output 2: evidence records kept by deterministic filter", f["kept"])]
    if funnel:
        lines += ["## Funnel", "", "| Step | Count |", "|---|---:|"] + [f"| {k} | {_fmt(v)} |" for k, v in funnel] + [""]

    if o1:
        lines += ["## Output 1 by target", "", "| Target | rsIDs |", "|---|---:|"]
        lines += [f"| {k} | {_fmt(v)} |" for k, v in o1["rsids_by_target"].items()]
        lines += [f"| union | {_fmt(o1['union_rsids'])} |", ""]

    a = report.get("annotation")
    if a:
        lines += ["## WGS bucket scope (selection, not measured savings)", ""]
        lines += [f"Gene bucket = gene body ± {a['flank_bp']:,} bp (GRCh38); intergenic policy: {a.get('intergenic_policy')}. "
                  f"Gene intervals available: {a['gene_intervals_available']}.", ""]
        cols = ["rsids", "rsids_not_in_any_region", "catalog_mapped_gene_ids", "gene_buckets", "variant_windows", "merged_regions", "selected_bp",
                "fraction_of_genome_bp", "fraction_of_gene_buckets", "fraction_of_gene_bucket_bp"]
        lines += ["| Set | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
        rows = [("union", a["union"])] + [(v["target_trait"], v) for v in a["per_target"].values()]
        for name, v in rows:
            lines.append(f"| {name} | " + " | ".join(_fmt(v.get(k), pct=k.startswith("fraction")) for k in cols) + " |")
        if a.get("scope"):
            lines += ["", f"Denominator: {a['scope']['gene_buckets']:,} gene buckets covering {a['scope']['gene_bucket_bp']:,} bp; genome {a['genome_bp']:,} bp."]
        lines.append("")

    o2 = report.get("output2")
    if o2:
        lines += ["## Output 2 by target", "", "| Target | rsIDs | rsIDs with evidence | evidence records |", "|---|---:|---:|---:|"]
        for k, v in o2["by_target"].items():
            lines.append(f"| {k} | {_fmt(v['rsids'])} | {_fmt(v['rsids_with_evidence'])} | {_fmt(v['evidence_records'])} |")
        lines += ["", f"Allele-level finding records: {_fmt(o2['allele_finding_records'])}", ""]

    d = report.get("distributions") or {}
    if d.get("rsids_by_distinct_gwas_studies"):
        lines += ["## Variants by number of independent GWAS studies (all genome-wide significant single-rsID variants)", "",
                  "| distinct GCST studies | rsIDs |", "|---|---:|"]
        lines += [f"| {b['bin']} | {_fmt(b['count'])} |" for b in d["rsids_by_distinct_gwas_studies"]]
        lines += ["", f"Threshold: ≥ {d['rsids_by_distinct_gwas_studies_threshold']} studies.", ""]
    if d.get("classification_examples"):
        lines += ["## LLM trait screen: top matched GWAS traits per target", "",
                  "| Target | GWAS trait | confidence | rationale | rsIDs |", "|---|---|---|---|---:|"]
        for t, rows in d["classification_examples"].items():
            for r in rows:
                lines.append(f"| {t} | {r['gwas_trait']} | {r['confidence']} | {r['rationale']} | {_fmt(r['rsids'])} |")
        lines.append("")
    if d.get("output1_target_combinations"):
        lines += ["## Output 1 overlap between targets", "", "| targets | rsIDs |", "|---|---:|"]
        lines += [f"| {c['targets']} | {_fmt(c['rsids'])} |" for c in d["output1_target_combinations"]] + [""]
    if d.get("top_genes_by_target"):
        lines += ["## Genes with the most target variants (within-gene rsIDs)", "", "| Target | genes (rsIDs) |", "|---|---|"]
        for t, genes in d["top_genes_by_target"].items():
            lines.append(f"| {t} | " + ", ".join(f"{g['gene_name']} ({g['rsids']})" for g in genes[:10]) + " |")
        lines.append("")
    if d.get("pmc_articles_per_target_variant"):
        lines += ["## PMC articles per target × variant pair", "", "| articles | pairs |", "|---|---:|"]
        lines += [f"| {b['bin']} | {_fmt(b['count'])} |" for b in d["pmc_articles_per_target_variant"]] + [""]
    if d.get("evidence"):
        e = d["evidence"]
        lines += ["## Evidence filter by target", "", "| Target | extracted | relevant | + substitution | + alleles (kept) |", "|---|---:|---:|---:|---:|"]
        for t, f in e["funnel_by_target"].items():
            lines.append(f"| {t} | {_fmt(f['extracted'])} | {_fmt(f['relevant'])} | {_fmt(f['relevant_substitution'])} | {_fmt(f['kept'])} |")
        for key, title in (("kept_study_design", "Study design (kept)"), ("kept_ancestry_mentions", "Ancestry mentions (kept)"),
                           ("kept_suitability", "Patient-education suitability (kept)"), ("kept_allele_check", "Allele check (kept)"),
                           ("quote_status_all", "Quote located in article (all extracted)")):
            if e.get(key):
                lines += ["", f"**{title}:** " + ", ".join(f"{k} {_fmt(v)}" for k, v in e[key].items())]
        lines.append("")

    perf = [(k, report[k]) for k in ("classification", "extraction") if report.get(k)]
    if perf:
        lines += ["## LLM stage throughput", "", "| Stage | tasks | succeeded | 1st-attempt success | attempts | wall clock (h) | succeeded/h | prompt tokens | completion tokens |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name, s in perf:
            wall = s.get("wall_clock_seconds")
            lines.append(
                f"| {name} | {_fmt(s['tasks'])} | {_fmt(s['by_state'].get('succeeded', 0))} | {_fmt(s['succeeded_first_attempt'])} | "
                f"{_fmt(s['attempts'])} | {_fmt(round(wall / 3600, 2) if wall else None)} | {_fmt(s.get('succeeded_per_hour'))} | "
                f"{_fmt(s.get('prompt_tokens'))} | {_fmt(s.get('completion_tokens'))} |"
            )
        lines.append("")
        hist = [(name, s["history"]) for name, s in perf if s.get("history")]
        if hist:
            lines += ["Counted above: the tasks behind the current outputs and their current attempts. Not counted "
                      "(ledger history): " + "; ".join(
                          f"{name} {h['tasks_outside_current_outputs']:,} tasks outside the current outputs, "
                          f"{h['archived_attempts']:,} archived attempts" for name, h in hist) + ".", ""]
    return "\n".join(lines)


def write_report(*, work_dir: Path, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    report = build_report(work_dir=work_dir, ledger=ledger, artifacts=artifacts)
    report["quality"] = build_quality(ledger=ledger, artifacts=artifacts)
    artifacts.write_json("report/metrics.json", report)
    artifacts.write_json("report/quality.json", report["quality"])
    md = render_markdown(report).rstrip("\n") + "\n\n" + "\n".join(render_quality(report["quality"]))
    atomic_write_text(artifacts.path("report/metrics.md"), md.rstrip("\n") + "\n")
    return report
