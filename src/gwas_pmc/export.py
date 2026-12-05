from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.extraction.runner import (
    EXCEEDS_CONTEXT,
    failed_task_status,
    iter_study_pairs,
    task_key,
)
from gwas_pmc.extraction.runner import TASK_TYPE as EXTRACTION_TASK_TYPE
from gwas_pmc.parquet_io import iter_parquet_rows, iter_parquet_rows_where
from gwas_pmc.prompt_templates import target_map
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import atomic_write_text, sha256_file

COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}

EVIDENCE_REVIEW_COLUMNS = [
    "target_id", "target_trait", "rsid", "pmcid", "kept", "status", "variant_type", "alleles",
    "catalog_risk_alleles", "allele_check", "direction_of_effect", "primary_p_value", "effect_size_measure",
    "effect_size_value", "study_design", "total_sample_size", "ancestry", "suitability_rating",
    "main_result_quote", "quote_status", "model_quote", "title", "journal", "year", "url", "expert_decision",
    "expert_note",
]


def allele_check(extracted: list[str], catalog: list[str]) -> str:
    """Cheap strand sanity flag for reviewers (not a correction).

    consistent        - every extracted allele is among Catalog-reported risk alleles for the rsID
    partial           - some extracted alleles match (the other is often the non-risk allele)
    possible_strand_flip - none match, but complements do: the paper may report the opposite strand
    no_overlap / no_catalog_allele / no_alleles
    """
    ext = {a for a in extracted if a in COMPLEMENT}
    cat = {a for a in catalog if a in COMPLEMENT}
    if not ext:
        return "no_alleles"
    if not cat:
        return "no_catalog_allele"
    if ext <= cat:
        return "consistent"
    if ext & cat:
        return "partial"
    if {COMPLEMENT[a] for a in ext} & cat:
        return "possible_strand_flip"
    return "no_overlap"


def _catalog_alleles(artifacts: ArtifactStore) -> dict[tuple[str, str], list[str]]:
    """Catalog risk alleles per (target_id, rsID), from the GWAS traits that matched that target."""
    path = artifacts.path("annotation/target_risk_alleles.parquet")
    if not path.exists():
        return {}
    return {(r["target_id"], r["rsid"]): list(r["risk_alleles"] or []) for r in iter_parquet_rows(path)}


def _lineage_sources(*, config: WorkflowConfig, snp_sets_path, filter_path, ledger: TaskLedger,
                     artifacts: ArtifactStore) -> dict:
    """Lookups that tie each exported record to its evidence and checks (loaded once per export)."""
    with ledger.connect() as conn:
        answers = {r["task_key"]: dict(r) for r in conn.execute(
            "SELECT task_key, attempt_no, prompt_hash, raw_response_path, parse_method FROM attempts "
            "WHERE task_type=? AND success=1", (EXTRACTION_TASK_TYPE,))}
        parsed = {r["task_key"]: r["output_sha256"] for r in conn.execute(
            "SELECT task_key, output_sha256 FROM tasks WHERE task_type='pmc_parse' AND state='succeeded'")}
    results = artifacts.path("classification/results.parquet")
    votes = {(r["disease_trait"], r["target_id"]): r["votes"]
             for r in iter_parquet_rows(results, columns=["disease_trait", "target_id", "votes"]) if r["target_id"]} \
        if results.exists() else {}
    output1 = {(r["target_id"], r["rsid"]): r for r in iter_parquet_rows(
        snp_sets_path, columns=["target_id", "rsid", "matching_gwas_traits", "n_target_supporting_studies"])}
    predicates = {(r["target_id"], r["rsid"], r["pmcid"]): {k: r[k] for k in ("status_relevant", "variant_type_substitution",
                                                                             "allele_details_nonempty")}
                  for r in iter_parquet_rows(filter_path)}
    return {"answers": answers, "parsed": parsed, "votes": votes, "output1": output1, "predicates": predicates,
            "catalog": _catalog_alleles(artifacts), "replicates": config.llm.classification.replicates}


def _relative(path: str | None, root: Path) -> str | None:
    if not path:
        return None
    try:
        return str(Path(path).resolve().relative_to(root.resolve()))
    except ValueError:
        return path


def _output1_basis(lineage: dict, target_id: str, rsid: str) -> dict:
    """Why (target, rsID) is in Output 1: the GWAS traits behind it and how each label was accepted."""
    row = lineage["output1"].get((target_id, rsid)) or {}
    traits = []
    for trait in row.get("matching_gwas_traits") or []:
        v = lineage["votes"].get((trait, target_id))
        traits.append({"gwas_trait": trait, "accepted_by": "llm_vote" if v else "expert",
                       "votes": f"{v}/{lineage['replicates']}" if v else None})
    return {"gwas_traits": traits, "n_gwas_studies": row.get("n_target_supporting_studies")}


def _record_lineage(lineage: dict, pair: dict, task, payload: dict, root: Path) -> dict:
    """Source evidence, model answer and check results for one retained (target, rsID, article) record."""
    key = task_key(pair)
    answer = lineage["answers"].get(key, {})
    raw = answer.get("raw_response_path")
    review = payload["review"]["association_assessment"]
    alleles = [d["allele"] for d in review["allele_details"]]
    return {
        "task_key": key,
        "rsid": pair["rsid"],
        "pmcid": pair["pmcid"],
        "source": {
            "source_xml_sha256": payload["article"].get("source_xml_sha256"),
            "parser_version": payload["article"].get("parser_version"),
            "parsed_article_sha256": lineage["parsed"].get(pair["pmcid"]),
            "rsid_mentions_in_article": pair.get("rsid_mentions"),
        },
        "model_answer": {
            "prompt_hash": answer.get("prompt_hash"),
            "attempt": answer.get("attempt_no"),
            "parse_method": answer.get("parse_method"),
            "raw_response": _relative(raw, root),
            "raw_response_sha256": sha256_file(raw) if raw and Path(raw).exists() else None,
            "extraction_output_sha256": task.output_sha256,
        },
        "checks": {
            "schema": "passed",
            "semantic": "passed",
            "quote": (payload.get("quote_check") or {}).get("status", "verbatim" if review["main_result_quote"] else "none"),
            "filter": lineage["predicates"].get((pair["target_id"], pair["rsid"], pair["pmcid"])),
            "allele_check": allele_check(alleles, lineage["catalog"].get((pair["target_id"], pair["rsid"]), [])),
        },
    }


def _slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip()).strip("._-")
    return value[:100] or "target"


def export_results(
    *,
    config: WorkflowConfig,
    snp_sets_path: str | Path,
    pairs_path: str | Path,
    filter_path: str | Path,
    ledger: TaskLedger,
    artifacts: ArtifactStore,
) -> dict:
    target_info = target_map(config.input.target_traits)
    rsids_by_target: dict[str, list[str]] = {x["target_id"]: [] for x in target_info}
    for row in iter_parquet_rows(snp_sets_path, columns=["target_id", "rsid"]):
        rsids_by_target[row["target_id"]].append(row["rsid"])
    for target_id in rsids_by_target:
        rsids_by_target[target_id] = sorted(set(rsids_by_target[target_id]))

    # Manual export must obey the same completion rule as the full workflow. This is streamed so
    # a large PMC pair table is not materialized in memory merely to check task status.
    incomplete_count = 0
    exceeds_context_count = 0
    for pair in iter_study_pairs(pairs_path):
        try:
            task = ledger.get(EXTRACTION_TASK_TYPE, task_key(pair))
        except KeyError:  # in scope but never started (e.g. extraction interrupted)
            task = None
        if task is not None and task.state == "failed" and failed_task_status(ledger, task.task_key) == EXCEEDS_CONTEXT:
            exceeds_context_count += 1  # article longer than the model context: excluded, not missing work
            continue
        if task is None or task.state != "succeeded":
            incomplete_count += 1
            if not config.export.allow_partial:
                raise RuntimeError(
                    "refusing final export because extraction work is incomplete/failed; "
                    "set export.allow_partial=true to explicitly permit partial export"
                )

    search_summary_path = artifacts.path("pmc/search_summary.parquet")
    scope_path = artifacts.path("extraction/study_scope.json")
    unavailable_path = artifacts.path("pmc/unavailable_documents.json")
    source_artifacts = {
        "snp_sets": {"path": str(Path(snp_sets_path)), "sha256": sha256_file(snp_sets_path)},
        "study_pairs": {"path": str(Path(pairs_path)), "sha256": sha256_file(pairs_path)},
        **({"study_scope": {"path": str(scope_path), "sha256": sha256_file(scope_path)}} if scope_path.exists() else {}),
        **({"unavailable_documents": {"path": str(unavailable_path), "sha256": sha256_file(unavailable_path)}}
           if unavailable_path.exists() else {}),
        "search_summary": {"path": str(search_summary_path), "sha256": sha256_file(search_summary_path)},
        "filter_decisions": {"path": str(Path(filter_path)), "sha256": sha256_file(filter_path)},
    }

    lineage = _lineage_sources(config=config, snp_sets_path=snp_sets_path, filter_path=filter_path, ledger=ledger,
                               artifacts=artifacts)
    outputs = []
    for target in target_info:
        target_id = target["target_id"]
        trait = target["target_trait"]
        final: dict[str, dict] = {rsid: {} for rsid in rsids_by_target[target_id]}
        used_titles: dict[str, set[str]] = {rsid: set() for rsid in rsids_by_target[target_id]}

        kept: set[tuple[str, str]] = set()
        for row in iter_parquet_rows_where(
            filter_path,
            column="target_id",
            value=target_id,
            columns=["rsid", "pmcid", "kept"],
        ):
            if row["kept"]:
                kept.add((row["rsid"], row["pmcid"]))

        retained_provenance: list[dict] = []
        for pair in iter_parquet_rows_where(
            pairs_path,
            column="target_id",
            value=target_id,
            columns=["target_id", "target_trait", "rsid", "pmcid", "rsid_mentions"],
        ):
            if (pair["rsid"], pair["pmcid"]) not in kept:
                continue
            task = ledger.get(EXTRACTION_TASK_TYPE, task_key(pair))
            if task.state != "succeeded" or not task.output_path:
                continue
            payload = json.loads(Path(task.output_path).read_text(encoding="utf-8"))
            article = payload["article"]
            title = (article.get("title") or "").strip() or pair["pmcid"]
            study_key = title
            if study_key in used_titles[pair["rsid"]]:
                study_key = f"{title} [{pair['pmcid']}]"
            used_titles[pair["rsid"]].add(study_key)
            final[pair["rsid"]][study_key] = {
                "Review": payload["review"],
                "Journal": article.get("journal", ""),
                "Year": article.get("year", ""),
                "URL": f"https://pmc.ncbi.nlm.nih.gov/articles/{pair['pmcid']}/",
            }
            retained_provenance.append(_record_lineage(lineage, pair, task, payload, artifacts.root))

        search_provenance = {}
        if search_summary_path.exists():
            for row in iter_parquet_rows_where(
                search_summary_path,
                column="target_id",
                value=target_id,
            ):
                row.pop("target_id", None)
                row.pop("target_trait", None)
                rsid = row.pop("rsid")
                search_provenance[rsid] = row

        not_searched = sorted(set(rsids_by_target[target_id]) - set(search_provenance), key=lambda r: int(r[2:]))
        provenance = {
            "target_id": target_id,
            "target_trait": trait,
            "partial_export": incomplete_count > 0,
            # rsIDs present in the export as {} because evidence curation was capped, not because no study was found.
            "rsids_not_searched": not_searched,
            "source_artifacts": source_artifacts,
            "searches_by_rsid": search_provenance,
            # Why each rsID is in Output 1 (GWAS traits and their classification votes or expert decision).
            "output1_by_rsid": {rsid: _output1_basis(lineage, target_id, rsid) for rsid in rsids_by_target[target_id]},
            # Each exported study: source article, model answer and the result of every check it passed.
            "retained_studies": retained_provenance,
        }

        filename = f"{target_id}_{_slug(trait)}.json"
        final_path, _ = artifacts.write_json(f"export/{filename}", final)
        prov_path, _ = artifacts.write_json(f"export/provenance/{target_id}.json", provenance)
        outputs.append({
            "target_id": target_id,
            "target_trait": trait,
            "output": str(final_path),
            "provenance": str(prov_path),
            "rsids": len(final),
            "rsids_with_evidence": sum(1 for v in final.values() if v),
            "evidence_records": sum(len(v) for v in final.values()),
        })

    review = write_review_and_allele_findings(
        config=config, filter_path=filter_path, ledger=ledger, artifacts=artifacts
    )
    return {"outputs": outputs, "incomplete_extractions": incomplete_count,
            "excluded_exceeds_context": exceeds_context_count, **review}


def write_review_and_allele_findings(*, config: WorkflowConfig, filter_path, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    """Expert-review sheet (every filter decision) + allele-level findings for genotype-matching RAG."""
    catalog = _catalog_alleles(artifacts)
    review_rows: list[dict] = []
    findings: list[str] = []
    check_counts: dict[str, int] = {}
    quote_counts: dict[str, int] = {}
    for row in iter_parquet_rows(filter_path):
        task = ledger.get(EXTRACTION_TASK_TYPE, task_key(row))
        if task.state != "succeeded" or not task.output_path:
            continue
        payload = json.loads(Path(task.output_path).read_text(encoding="utf-8"))
        review = payload["review"]
        article = payload["article"]
        a = review["association_assessment"]
        alleles = [d["allele"] for d in a["allele_details"]]
        cat = catalog.get((row["target_id"], row["rsid"]), [])
        check = allele_check(alleles, cat)
        # 0.2.2+: how the quote was located in the article (absent in older payloads, whose quotes passed the
        # strict verbatim check or the task failed).
        qc = payload.get("quote_check") or {"status": "verbatim" if a["main_result_quote"] else "none",
                                            "model_quote": a["main_result_quote"]}
        quote_counts[qc["status"]] = quote_counts.get(qc["status"], 0) + 1
        url = f"https://pmc.ncbi.nlm.nih.gov/articles/{row['pmcid']}/"
        review_rows.append({
            "target_id": row["target_id"], "target_trait": row["target_trait"], "rsid": row["rsid"], "pmcid": row["pmcid"],
            "kept": "yes" if row["kept"] else "no", "status": a["status"], "variant_type": a["variant_type"],
            "alleles": ",".join(alleles), "catalog_risk_alleles": ",".join(cat), "allele_check": check,
            "direction_of_effect": a["direction_of_effect"], "primary_p_value": a["primary_p_value"],
            "effect_size_measure": a["effect_size_measure"], "effect_size_value": a["effect_size_value"],
            "study_design": review["study_design"],
            "total_sample_size": review["methods_and_population"]["total_sample_size"],
            "ancestry": ",".join(review["methods_and_population"]["ancestry"]),
            "suitability_rating": review["patient_education_suitability"]["suitability_rating"],
            "main_result_quote": a["main_result_quote"] or "",
            "quote_status": qc["status"],
            # The model's own wording, shown only when it differs from the stored article text.
            "model_quote": (qc.get("model_quote") or "") if qc.get("model_quote") != a["main_result_quote"] else "",
            "title": article.get("title", ""), "journal": article.get("journal", ""), "year": article.get("year", ""),
            "url": url, "expert_decision": "", "expert_note": "",
        })
        if not row["kept"]:
            continue
        check_counts[check] = check_counts.get(check, 0) + 1
        for d in a["allele_details"]:
            findings.append(json.dumps({
                "task_key": task_key(row),
                "topic": row["target_trait"],
                "target_id": row["target_id"],
                "rsid": row["rsid"],
                "allele": d["allele"],
                "allele_role": d["role"],
                "finding": d["biological_or_phenotypic_effect"],
                "plain_language": d["patient_friendly_explanation"],
                "direction_of_effect": a["direction_of_effect"],
                "study_design": review["study_design"],
                "suitability_rating": review["patient_education_suitability"]["suitability_rating"],
                "main_result_quote": a["main_result_quote"],
                "quote_status": qc["status"],
                "pmcid": row["pmcid"],
                "title": article.get("title", ""),
                "journal": article.get("journal", ""),
                "year": article.get("year", ""),
                "url": url,
                "catalog_risk_alleles": cat,
                "allele_check": check,
            }, ensure_ascii=False, sort_keys=True))

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=EVIDENCE_REVIEW_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(review_rows)
    review_path = artifacts.path("review/evidence_review.csv")
    atomic_write_text(review_path, buf.getvalue())
    findings_path = artifacts.path("export/allele_findings.jsonl")
    atomic_write_text(findings_path, "".join(line + "\n" for line in findings))
    return {
        "evidence_review": str(review_path),
        "allele_findings": str(findings_path),
        "allele_finding_records": len(findings),
        "kept_records_by_allele_check": dict(sorted(check_counts.items())),
        "reviewed_records_by_quote_status": dict(sorted(quote_counts.items())),
    }
