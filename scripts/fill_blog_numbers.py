"""Fill {{metrics:<dotted.path>|<format>}} and {{table:<name>}} placeholders from report/metrics.json.

    python scripts/fill_blog_numbers.py runs/three_high/artifacts/report/metrics.json docs/blog/post.md \
        > docs/blog/post.rendered.md

Formats: int (default, thousands separators), pct, mb (bp -> Mb), hours (seconds -> h), raw.
Tables: output1, classification_examples, bucket_scope, top_genes, evidence, processing.
Unresolved placeholders are left visible as [[TBD: path]] and listed on stderr, so a draft can never
silently publish a number that the run did not produce.
"""
from __future__ import annotations

import json
import re
import sys

PLACEHOLDER = re.compile(r"\{\{metrics:([A-Za-z0-9_.\- ]+?)(?:\|(\w+))?\}\}")
TABLE = re.compile(r"\{\{table:(\w+)\}\}")
TARGETS = ["Hyperlipidemia", "Hypertension", "Hyperglycemia"]


def _md(header: list[str], rows: list[list], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    sep = ["---:" if a == "r" else "---" for a in align]
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(sep) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _i(v) -> str:
    return "–" if v is None else (f"{v:,}" if isinstance(v, int) else str(v))


def _pct(v) -> str:
    return "–" if v is None else (f"{v:.2%}" if abs(v) < 0.01 else f"{v:.1%}")


def table(name: str, m: dict) -> str:
    d = m.get("distributions") or {}
    if name == "output1":
        conf = d["matched_traits_by_confidence"]
        ann = (m.get("annotation") or {}).get("per_target", {})
        ann_by_name = {v["target_trait"]: v for v in ann.values()}
        rows = []
        for t in TARGETS:
            c = conf.get(t, {})
            a = ann_by_name.get(t, {})
            rows.append([t, f"{c.get('high', 0)} / {c.get('medium', 0)} / {c.get('low', 0)}" + (f" (+{c['expert']} expert)" if c.get("expert") else ""),
                         _i(m["output1"]["rsids_by_target"].get(t)), _i(a.get("gene_buckets")), _i(a.get("variant_windows"))])
        rows.append(["Union", "", _i(m["output1"]["union_rsids"]), _i(m["annotation"]["union"].get("gene_buckets")),
                     _i(m["annotation"]["union"].get("variant_windows"))])
        return _md(["Target", "GWAS traits matched (high / medium / low)", "rsIDs", "gene buckets", "variant windows"], rows, "llrrr")
    if name == "classification_examples":
        rows = []
        for t in TARGETS:
            for r in d["classification_examples"].get(t, [])[:3]:
                rows.append([t, r["gwas_trait"], r["confidence"], r["rationale"], _i(r["rsids"])])
        return _md(["Target", "GWAS trait text", "confidence", "LLM rationale", "rsIDs"], rows, "llllr")
    if name == "bucket_scope":
        a = m["annotation"]
        rows = []
        for label, v in [("Union (PoC)", a["union"])] + [(v["target_trait"], v) for v in a["per_target"].values()]:
            rows.append([label, _i(v["rsids"]), _i(v["gene_buckets"]), _i(v["variant_windows"]), _i(v["merged_regions"]),
                         f"{v['selected_bp'] / 1e6:,.1f}", _pct(v.get("fraction_of_gene_buckets")), _pct(v.get("fraction_of_genome_bp"))])
        return _md(["", "rsIDs", "gene buckets", "variant windows", "merged regions", "selected Mb", "% of gene buckets",
                    "% of GRCh38"], rows)
    if name == "top_genes":
        rows = [[t, ", ".join(f"{g['gene_name']} ({g['rsids']})" for g in d["top_genes_by_target"].get(t, [])[:8])] for t in TARGETS]
        return _md(["Target", "genes with the most target rsIDs (rsIDs in gene)"], rows, "ll")
    if name == "evidence":
        f = d["evidence"]["funnel_by_target"]
        o2 = m["output2"]["by_target"]
        rows = [[t, _i(o2.get(t, {}).get("rsids")), _i(f[t]["extracted"]), _i(f[t]["relevant"]), _i(f[t]["kept"]),
                 _i(o2.get(t, {}).get("rsids_with_evidence"))] for t in TARGETS if t in f]
        return _md(["Target", "rsIDs", "article extractions", "relevant", "evidence records kept", "rsIDs with ≥ 1 record"], rows)
    if name == "processing":
        g, c, p, e, fl = m["gwas"], m["classification"], m["pmc"], m["extraction"], m["filter"]
        rows = [
            ["GWAS associations screened", _i(g["association_rows_screened"])],
            ["Candidate variants (p ≤ 5×10⁻⁸, ≥ 4 GWAS studies)", _i(g["qualifying_rsids"])],
            ["GWAS trait texts classified by the LLM", _i(g["unique_gwas_traits"])],
            ["Trait texts matched to a target", _i(c.get("traits_with_any_match"))],
            ["Output 1: target-associated variants", _i(m["output1"]["union_rsids"])],
            ["PMC articles retrieved", _i(p.get("unique_pmcids"))],
            ["Target × variant × article tasks whose article mentions the variant", _i(p.get("candidate_tasks_mentioning_rsid"))],
            ["Studies reviewed by the LLM (target × variant × article)", _i(e["by_state"].get("succeeded"))],
            ["Output 2: evidence records retained", _i(fl["kept"])],
            ["Trait classification: wall clock / first-attempt success",
             f"{c['wall_clock_seconds'] / 3600:,.1f} h / {c['succeeded_first_attempt'] / max(c['tasks'], 1):.1%}"],
            ["Study extraction: wall clock / throughput",
             f"{e['wall_clock_seconds'] / 3600:,.1f} h / {e.get('succeeded_per_hour', 0):,.0f} articles per hour"],
        ]
        return _md(["Step", "Count"], rows, "lr")
    raise KeyError(name)


def lookup(data, path: str):
    cur = data
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            raise KeyError(path)
    return cur


def fmt(value, kind: str | None) -> str:
    if kind == "pct":
        return f"{value:.2%}" if abs(value) < 0.01 else f"{value:.1%}"
    if kind == "mb":
        return f"{value / 1e6:,.1f} Mb"
    if kind == "hours":
        return f"{value / 3600:,.1f} h"
    if kind == "raw":
        return str(value)
    if isinstance(value, float):
        return f"{value:,.1f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def render(text: str, metrics: dict) -> tuple[str, list[str]]:
    missing: list[str] = []

    def sub(m: re.Match) -> str:
        path, kind = m.group(1).strip(), m.group(2)
        try:
            value = lookup(metrics, path)
        except KeyError:
            missing.append(path)
            return f"[[TBD: {path}]]"
        if value is None:
            missing.append(path)
            return f"[[TBD: {path}]]"
        return fmt(value, kind)

    def sub_table(m: re.Match) -> str:
        try:
            return table(m.group(1), metrics)
        except (KeyError, TypeError, ZeroDivisionError):
            missing.append("table:" + m.group(1))
            return f"[[TBD: table {m.group(1)}]]"

    text = TABLE.sub(sub_table, text)
    return PLACEHOLDER.sub(sub, text), missing


def main(metrics_path: str, post_path: str) -> int:
    metrics = json.loads(open(metrics_path, encoding="utf-8").read())
    text, missing = render(open(post_path, encoding="utf-8").read(), metrics)
    sys.stdout.write(text)
    for path in sorted(set(missing)):
        print(f"unresolved: {path}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
