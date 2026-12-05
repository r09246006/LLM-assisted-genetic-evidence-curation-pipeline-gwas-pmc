from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.prompt_templates import target_map
from gwas_pmc.state import ArtifactStore
from gwas_pmc.util import atomic_write_text, sha256_file

REVIEW_COLUMNS = [
    "target_id",
    "target_trait",
    "gwas_trait",
    "llm_votes",
    "llm_confidence",
    "llm_rationale",
    "n_rsids",
    "n_association_rows",
    "n_gwas_studies",
    "in_output1",
    "expert_decision",
    "expert_note",
]
EXPERT_DECISIONS = {"include", "exclude"}


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for SNP-set artifacts") from exc
    return pa, pq


def load_expert_overrides(path: str | Path, *, targets: list[dict], known_traits: set[str]) -> dict[tuple[str, str], dict]:
    """Read expert decisions keyed by (gwas_trait, target_id).

    Accepts the classification review sheet written by this stage (edited in a spreadsheet) or a minimal
    CSV with columns ``gwas_trait``, ``target`` (target ID or name) and ``expert_decision``. Blank
    decisions mean "accept the LLM screen". Unknown traits/targets are errors so typos never pass silently.
    """
    by_id = {t["target_id"]: t["target_id"] for t in targets}
    by_name = {t["target_trait"].casefold(): t["target_id"] for t in targets}
    decisions: dict[tuple[str, str], dict] = {}
    with Path(path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for line_no, row in enumerate(reader, start=2):
            decision = (row.get("expert_decision") or "").strip().lower()
            if not decision:
                continue
            if decision not in EXPERT_DECISIONS:
                raise ValueError(f"{path}:{line_no}: expert_decision must be include/exclude, got {decision!r}")
            trait = (row.get("gwas_trait") or "").strip()
            if trait not in known_traits:
                raise ValueError(f"{path}:{line_no}: GWAS trait {trait!r} is not among qualifying GWAS traits")
            target_ref = (row.get("target_id") or row.get("target") or "").strip()
            target_id = by_id.get(target_ref) or by_name.get(target_ref.casefold())
            if target_id is None:
                raise ValueError(f"{path}:{line_no}: unknown target {target_ref!r}")
            key = (trait, target_id)
            if key in decisions and decisions[key]["decision"] != decision:
                raise ValueError(f"{path}:{line_no}: conflicting expert decisions for {trait!r} / {target_id}")
            decisions[key] = {"decision": decision, "note": (row.get("expert_note") or "").strip(), "line": line_no}
    return decisions


def build_snp_sets(
    *,
    config: WorkflowConfig,
    associations_path: str | Path,
    classification_path: str | Path,
    artifacts: ArtifactStore,
) -> dict:
    pa, pq = _require_pyarrow()
    targets = target_map(config.input.target_traits)
    target_lookup = {x["target_id"]: x["target_trait"] for x in targets}
    # results.parquet holds only labels kept by the classification vote; discarded labels never get here.
    class_rows = pq.read_table(classification_path).to_pylist()
    known_traits = {r["disease_trait"] for r in class_rows}
    llm_matches: dict[tuple[str, str], dict] = {}
    for row in class_rows:
        if row["target_id"]:
            llm_matches[(row["disease_trait"], row["target_id"])] = row

    overrides: dict[tuple[str, str], dict] = {}
    overrides_hash = None
    if config.snp_sets.overrides_csv is not None:
        overrides_hash = sha256_file(config.snp_sets.overrides_csv)  # hash what was read, before any rewrite
        overrides = load_expert_overrides(config.snp_sets.overrides_csv, targets=targets, known_traits=known_traits)

    # Which (GWAS trait, target) pairs feed Output 1: labels kept by the vote -> expert decisions.
    accepted: dict[tuple[str, str], str] = {key: "llm_vote" for key in llm_matches}
    decision_counts = {"llm_vote_kept": len(llm_matches), "expert_included": 0, "expert_excluded": 0}
    for key, item in overrides.items():
        if item["decision"] == "exclude":
            if accepted.pop(key, None) is not None:
                decision_counts["expert_excluded"] += 1
        else:
            if key not in accepted:
                decision_counts["expert_included"] += 1
            accepted[key] = "expert"

    trait_targets: dict[str, set[str]] = defaultdict(set)
    for trait, target_id in accepted:
        trait_targets[trait].add(target_id)

    # Per (trait,target) statistics for the expert review sheet: every vote-kept label and every expert decision,
    # so reviewers see what an override changed.
    review_keys = set(llm_matches) | set(overrides)
    review_stats: dict[tuple[str, str], dict] = {k: {"rsids": set(), "rows": 0, "studies": set()} for k in review_keys}
    traits_for_review: dict[str, set[str]] = defaultdict(set)
    for trait, target_id in review_keys:
        traits_for_review[trait].add(target_id)

    support: dict[tuple[str, str], dict] = {}
    pf = pq.ParquetFile(associations_path)
    for batch in pf.iter_batches(columns=["rsid", "disease_trait", "study_accession"]):
        for row in batch.to_pylist():
            trait = row["disease_trait"]
            for target_id in traits_for_review.get(trait, ()):
                st = review_stats[(trait, target_id)]
                st["rsids"].add(row["rsid"])
                st["rows"] += 1
                st["studies"].add(row["study_accession"])
            for target_id in trait_targets.get(trait, ()):
                key = (target_id, row["rsid"])
                item = support.setdefault(key, {"traits": set(), "studies": set(), "rows": 0})
                item["traits"].add(trait)
                item["studies"].add(row["study_accession"])
                item["rows"] += 1

    rows = []
    per_target: dict[str, list[str]] = {tid: [] for tid in target_lookup}
    for (target_id, rsid), item in sorted(support.items()):
        per_target[target_id].append(rsid)
        rows.append({
            "target_id": target_id,
            "target_trait": target_lookup[target_id],
            "rsid": rsid,
            "matching_gwas_traits": sorted(item["traits"]),
            "supporting_gwas_study_accessions": sorted(item["studies"]),
            "n_supporting_rows": item["rows"],
            "n_target_supporting_studies": len(item["studies"]),
        })

    schema = pa.schema([
        ("target_id", pa.string()),
        ("target_trait", pa.string()),
        ("rsid", pa.string()),
        ("matching_gwas_traits", pa.list_(pa.string())),
        ("supporting_gwas_study_accessions", pa.list_(pa.string())),
        ("n_supporting_rows", pa.int64()),
        ("n_target_supporting_studies", pa.int64()),
    ])
    table = pa.Table.from_pylist(rows, schema=schema)
    out_path = artifacts.path("snp_sets/snp_sets.parquet")
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(out_path)

    for target_id, rsids in per_target.items():
        artifacts.write_json(f"snp_sets/{target_id}.json", sorted(rsids))
    artifacts.write_json("snp_sets/targets.json", targets)

    review_path = write_classification_review(
        artifacts=artifacts, targets=targets, llm_matches=llm_matches, overrides=overrides,
        accepted=accepted, review_stats=review_stats, replicates=config.llm.classification.replicates,
    )
    applied = {
        "rule": "label kept by >= min_votes of replicates classification runs, then expert include/exclude",
        "replicates": config.llm.classification.replicates,
        "min_votes": config.llm.classification.min_votes,
        "overrides_csv": str(config.snp_sets.overrides_csv) if config.snp_sets.overrides_csv else None,
        "overrides_csv_sha256": overrides_hash,
        "counts": decision_counts,
        "accepted_pairs": len(accepted),
    }
    artifacts.write_json("snp_sets/selection.json", applied)

    union = sorted({r["rsid"] for r in rows})
    matched_traits = {tid: sorted({t for (t, k) in accepted if k == tid}) for tid in target_lookup}
    return {
        "path": str(out_path),
        "target_counts": {target_lookup[k]: len(v) for k, v in per_target.items()},
        "matched_gwas_traits": {target_lookup[k]: len(v) for k, v in matched_traits.items()},
        "union_rsids": len(union),
        "pair_count": len(rows),
        "selection": applied,
        "classification_review": str(review_path),
    }


def write_classification_review(*, artifacts: ArtifactStore, targets, llm_matches, overrides, accepted, review_stats,
                                replicates: int = 1) -> Path:
    """Spreadsheet-friendly sheet for experts: one row per screened (target, GWAS trait) match.

    Experts fill ``expert_decision`` (include/exclude) and pass the file back as ``snp_sets.overrides_csv``.
    """
    names = {t["target_id"]: t["target_trait"] for t in targets}
    order = {t["target_id"]: i for i, t in enumerate(targets)}
    conf_order = {"high": 0, "medium": 1, "low": 2, None: 3}
    lines = []
    for (trait, target_id) in sorted(
        review_stats,
        key=lambda k: (order[k[1]], conf_order.get((llm_matches.get(k) or {}).get("confidence")), -len(review_stats[k]["rsids"]), k[0]),
    ):
        llm = llm_matches.get((trait, target_id)) or {}
        ov = overrides.get((trait, target_id)) or {}
        st = review_stats[(trait, target_id)]
        lines.append({
            "target_id": target_id,
            "target_trait": names[target_id],
            "gwas_trait": trait,
            "llm_votes": f"{llm['votes']}/{replicates}" if llm.get("votes") else "",
            "llm_confidence": llm.get("confidence") or "",
            "llm_rationale": llm.get("rationale") or "",
            "n_rsids": len(st["rsids"]),
            "n_association_rows": st["rows"],
            "n_gwas_studies": len(st["studies"]),
            "in_output1": "yes" if (trait, target_id) in accepted else "no",
            "expert_decision": ov.get("decision", ""),
            "expert_note": ov.get("note", ""),
        })
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=REVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(lines)
    path = artifacts.path("review/classification_review.csv")
    atomic_write_text(path, buf.getvalue())
    return path
