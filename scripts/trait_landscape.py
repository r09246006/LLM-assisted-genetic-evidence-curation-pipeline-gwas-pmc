"""Pre-run evidence: how GWAS trait wording makes naive keyword screening unreliable.

Usage: python scripts/trait_landscape.py <work_dir>/artifacts/gwas
Prints Markdown. Keyword families are deliberately naive; they are NOT the workflow's selection rule.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

FAMILIES = {
    "lipid words": r"cholesterol|triglycerid|lipoprotein|\blipid|\bLDL|\bHDL|dyslipid",
    "blood-pressure words": r"blood pressure|hypertens",
    "glucose/diabetes words": r"glucose|glycated|glycaemi|glycemi|HbA1c|hemoglobin A1c|diabet|insulin",
}
TRAPS = {
    "other measurement taken *in* a patient subgroup": r"\blevels? in .*(hypertension|diabet|dyslipid)",
    "interaction / stratified analyses": r"\bx\b|interaction|stratif|\bin (non-)?(type 2 )?diabet|\bin (men|women|females|males)\b",
    "medication use": r"medication|drug|statin|treatment",
    "lipoprotein subclass / NMR metabolomics": r"particle|very large|very small|\bin (small|medium|large) (HDL|LDL|VLDL)|IDL",
    "ratios or composite traits": r"\bratios?\b|composite|factor analysis",
    "multi-trait (MTAG) / adjusted variants": r"MTAG|adjusted for|conditioned on",
}


def main(gwas_dir: str) -> None:
    gwas = Path(gwas_dir)
    traits = pq.read_table(gwas / "traits.parquet").column("disease_trait").to_pylist()
    assoc = pq.read_table(gwas / "associations.parquet", columns=["rsid", "disease_trait"]).to_pylist()
    rsids_by_trait: dict[str, set] = {}
    for r in assoc:
        rsids_by_trait.setdefault(r["disease_trait"], set()).add(r["rsid"])

    print(f"Qualifying GWAS trait descriptions: {len(traits):,}\n")
    print("| Naive keyword family | trait strings | rsIDs |\n|---|---:|---:|")
    hits: dict[str, set] = {}
    for name, pat in FAMILIES.items():
        hits[name] = {t for t in traits if re.search(pat, t, re.I)}
        rs = set().union(*(rsids_by_trait[t] for t in hits[name])) if hits[name] else set()
        print(f"| {name} | {len(hits[name]):,} | {len(rs):,} |")
    any_hit = set().union(*hits.values())
    multi = [t for t in any_hit if sum(t in h for h in hits.values()) > 1]
    print(f"\nTrait strings matching keywords of more than one target: {len(multi):,}\n")
    print("| Pattern among keyword hits | trait strings | example |\n|---|---:|---|")
    for name, pat in TRAPS.items():
        found = sorted((t for t in any_hit if re.search(pat, t, re.I)), key=lambda t: (-len(rsids_by_trait[t]), t))
        ex = found[0] if found else ""
        print(f"| {name} | {len(found):,} | {ex.replace('|', '/')} |")
    print("\nExamples where a keyword points to the wrong target or to no target:\n")
    subgroup = sorted(t for t in traits if "Chronic kidney disease with hypertension and no diabetes" in t)
    if subgroup:
        print(f"- {len(subgroup):,} proteomics traits of the form `<protein> level in Chronic kidney disease with hypertension "
              f"and no diabetes`, e.g. `{subgroup[0]}`: they contain both 'hypertension' and 'diabetes' but measure neither")
    for t in ["Triglyceride levels in non-type 2 diabetes", "Insulin-like growth factor 1 levels",
              "Medication use (drugs used in diabetes)", "Takes medication for high blood pressure?",
              "Systolic blood pressure x alcohol consumption interaction (2df test)",
              "Type 2 diabetes with ophthalmic manifestations (PheCode 250.23)"]:
        if t in rsids_by_trait:
            print(f"- `{t}` ({len(rsids_by_trait[t]):,} rsIDs)")


if __name__ == "__main__":
    main(sys.argv[1])
