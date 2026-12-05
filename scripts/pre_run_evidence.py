"""Pre-run evidence that needs no LLM: Stage 0 funnel and rsID -> position/gene mapping coverage.

Usage: python scripts/pre_run_evidence.py <work_dir>/artifacts/gwas
Prints Markdown.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from gwas_pmc.annotation import collect_variant_facts


def main(gwas_dir: str) -> None:
    gwas = Path(gwas_dir)
    stats = json.loads((gwas / "stats.json").read_text())
    c = stats["counts"]
    print(f"Source: `{Path(stats['archive_member']).name}` (sha256 `{stats['source_archive_sha256'][:12]}…`)\n")
    print("| Stage 0 step | rows / items |\n|---|---:|")
    for label, key in [
        ("Association rows in the Catalog release", "total_rows"),
        ("Excluded: p > 5e-8", "excluded_above_p_value_threshold"),
        ("Excluded: SNPS not a single valid rsID", "excluded_invalid_rsid"),
        ("Excluded: multi-SNP / haplotype / interaction rows", "excluded_multi_variant_association"),
        ("Excluded: invalid p-value or missing trait", None),
        ("Genome-wide significant single-rsID rows", "prefilter_eligible_rows"),
        ("Excluded: rsID reported by < 4 distinct GWAS studies", "excluded_insufficient_distinct_studies"),
        ("Qualifying association rows", "qualifying_association_rows"),
        ("Qualifying rsIDs", "qualifying_rsids"),
        ("Unique GWAS trait descriptions (LLM screening input)", "unique_gwas_traits"),
    ]:
        value = c.get(key, 0) if key else c.get("excluded_invalid_p_value", 0) + c.get("excluded_missing_disease_trait", 0)
        print(f"| {label} | {value:,} |")

    rsids = set(pq.read_table(gwas / "rsid_summary.parquet").column("rsid").to_pylist())
    facts = collect_variant_facts(gwas / "associations.parquet", rsids)
    n = len(facts)
    mapping = Counter(f["mapping"] for f in facts.values())
    with_pos = sum(1 for f in facts.values() if f["pos"])
    conflict = sum(1 for f in facts.values() if f["position_conflict"])
    risk = sum(1 for f in facts.values() if f["risk_alleles"])
    print(f"\nrsID annotation readiness over all {n:,} qualifying rsIDs (from Catalog columns, GRCh38/Ensembl):\n")
    print("| Property | rsIDs | share |\n|---|---:|---:|")
    for label, v in [
        ("GRCh38 position available", with_pos),
        ("Position conflicts across rows", conflict),
        ("Inside ≥1 Ensembl gene (SNP_GENE_IDS)", mapping["within_gene"]),
        ("Intergenic, mapped to flanking genes", mapping["flanking_genes"]),
        ("No gene mapping", mapping["unmapped"]),
        ("≥1 Catalog risk allele (A/C/G/T)", risk),
    ]:
        print(f"| {label} | {v:,} | {v / n:.1%} |")


if __name__ == "__main__":
    main(sys.argv[1])
