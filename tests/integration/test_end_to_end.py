"""Full workflow on a synthetic Catalog with fake SGLang/NCBI clients: every stage, artifacts and report."""
import csv
import dataclasses
import json

import yaml

from gwas_pmc.config import load_config
from gwas_pmc.lookup import load_findings, match_findings
from gwas_pmc.parquet_io import iter_parquet_rows
from gwas_pmc.workflow import Workflow
from helpers import FakeNcbi, FakeSGLang, write_catalog_archive, write_gtf

TARGETS = [
    {"name": "Hyperlipidemia", "definition": "Blood lipid levels and lipid disorders.", "search_term": "hyperlipidemia OR cholesterol"},
    {"name": "Hypertension", "definition": "Blood pressure levels and hypertension."},
    {"name": "Hyperglycemia", "definition": "Blood glucose / HbA1c levels and type 2 diabetes."},
]


def make_config(tmp_path, **overrides):
    write_catalog_archive(tmp_path / "catalog.tar.xz")
    write_gtf(tmp_path / "genes.gtf")
    cfg = {
        "version": 1,
        "input": {"gwas_archive": "catalog.tar.xz", "target_traits": TARGETS},
        "llm": {"classification": {"batch_size": 2, "extra_request_body": {"reasoning_effort": "medium"}},
                "extraction": {"output_token_cap": 4096, "minimum_output_tokens": 512},
                "extra_request_body": {"reasoning_effort": "high"}},
        "annotation": {"gene_gtf": "genes.gtf", "flank_bp": 10000},
        "state": {"work_dir": "runs", "cache_dir": "cache"},
    }
    cfg.update(overrides)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return load_config(path)


def test_full_workflow_produces_both_outputs_and_report(tmp_path):
    config, config_path = make_config(tmp_path)
    wf = Workflow(config, config_path)
    llm, ncbi = FakeSGLang(config.llm), FakeNcbi()
    results = wf.run_all(llm_client=llm, ncbi_client=ncbi)
    art = config.state.work_dir / "artifacts"

    # Stage 0: rs500 has only 3 studies; haplotype + weak rows excluded.
    assert results["preprocess"]["counts"]["qualifying_rsids"] == 4
    assert results["preprocess"]["counts"]["excluded_multi_variant_association"] == 1

    # Output 1: Height (rs400) matches nothing; rs300 is in two targets.
    o1 = results["snp_sets"]
    assert o1["target_counts"] == {"Hyperlipidemia": 2, "Hypertension": 1, "Hyperglycemia": 1}
    assert o1["union_rsids"] == 3
    assert {"reasoning_effort": "medium"} in llm.bodies  # per-stage request body reached the classifier
    assert {"reasoning_effort": "high"} in llm.bodies    # global body used for extraction

    # Annotation: rs200 is intergenic, 450 kb from GENEA -> needs a variant window.
    ann = json.loads((art / "annotation/summary.json").read_text())
    assert ann["union"]["rsids_by_coverage"] == {"gene_bucket": 2, "variant_window": 1}
    # Default intergenic policy: far flanking genes are annotation only -> buckets GENEA, GENEC + 1 window.
    assert ann["union"]["gene_buckets"] == 2
    assert ann["union"]["catalog_mapped_gene_ids"] == 3
    bed = (art / "annotation/selected_regions.bed").read_text().splitlines()
    assert bed[0].startswith("chr1\t990000\t1110000")
    assert ann["scope"]["gene_buckets"] == 5
    variants = {r["rsid"]: r for r in csv.DictReader((art / "annotation/variant_annotation.tsv").open(), delimiter="\t")}
    assert variants["rs200"]["gene_names"] == "GENEA,GENEB" and variants["rs200"]["covered_by"] == "variant_window"
    assert 0 < ann["union"]["fraction_of_genome_bp"] < 0.001

    # PMC: one '<search_term> AND rsID' search per pair (search_term parenthesised), no rsID-only search.
    assert "(hyperlipidemia OR cholesterol) AND rs100" in ncbi.queries
    assert len(ncbi.queries) == 4 and "rs100" not in ncbi.queries
    # Task filter: the ...3 articles cite the rsID only in their reference list.
    assert results["pmc"]["rsid_mentions"]["rsid_article_pairs_checked"] == 9
    assert results["pmc"]["rsid_mentions"]["not_mentioning_rsid"] == 3
    assert results["extraction"]["scope"]["excluded"] == {"rsid_not_in_article": 4}
    # Extraction + filter: articles ending in 1 report the T allele, ending in 2 report A.
    assert results["extraction"]["failed"] == 0
    assert results["filter"]["kept"] == results["filter"]["decisions"] > 0

    # Output 2: compatibility JSON per target, review sheet, allele findings and lookup.
    hl = json.loads(next((art / "export").glob("T0001_*.json")).read_text())
    assert set(hl) == {"rs100", "rs300"}
    assert all(len(v) == 2 for v in hl.values())
    review = list(csv.DictReader((art / "review/evidence_review.csv").open()))
    assert {r["allele_check"] for r in review if r["rsid"] == "rs100"} == {"consistent", "possible_strand_flip"}
    findings = load_findings(art / "export/allele_findings.jsonl")
    hits = match_findings(findings, topic="hyperlipidemia", variants=["rs100-TT"])
    assert hits and all(h["allele"] == "T" and h["allele_copies"] == 2 for h in hits)

    # Report numbers agree with stage outputs.
    report = json.loads((art / "report/metrics.json").read_text())
    assert report["output1"]["union_rsids"] == 3
    assert report["filter"]["kept"] == results["filter"]["kept"]
    assert report["classification"]["by_state"] == {"succeeded": results["classification"]["batches"]}
    assert "| Output 1: target-associated rsIDs (union) | 3 |" in (art / "report/metrics.md").read_text()
    assert report["pmc"]["candidate_study_tasks"] == 12 and report["pmc"]["candidate_tasks_mentioning_rsid"] == 8


def test_rerun_is_idempotent_and_expert_overrides_apply(tmp_path):
    config, config_path = make_config(tmp_path)
    llm, ncbi = FakeSGLang(config.llm), FakeNcbi()
    Workflow(config, config_path).run_all(llm_client=llm, ncbi_client=ncbi)
    calls = dict(llm.calls)

    # Expert edits the review sheet: drop "Fasting glucose" from Hyperglycemia, add "Height" to Hypertension.
    review_path = config.state.work_dir / "artifacts/review/classification_review.csv"
    rows = list(csv.DictReader(review_path.open()))
    for r in rows:
        if r["gwas_trait"] == "Fasting glucose" and r["target_trait"] == "Hyperglycemia":
            r["expert_decision"] = "exclude"
    rows.append({**rows[0], "target_id": "T0002", "target_trait": "Hypertension", "gwas_trait": "Height",
                 "llm_confidence": "", "expert_decision": "include", "expert_note": "test"})
    overrides = tmp_path / "expert.csv"
    with overrides.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader(); w.writerows(rows)

    config2, path2 = make_config(tmp_path, snp_sets={"overrides_csv": "expert.csv"})
    wf = Workflow(config2, path2)
    wf.preprocess(); wf.classify(llm)
    o1 = wf.snp_sets()
    assert o1["target_counts"] == {"Hyperlipidemia": 2, "Hypertension": 2, "Hyperglycemia": 0}
    assert o1["selection"]["counts"]["expert_excluded"] == 1
    assert o1["selection"]["counts"]["expert_included"] == 1
    # Classification was fully reused from the ledger (no new LLM calls).
    assert llm.calls["classification"] == calls["classification"]


def test_evidence_cap_limits_curation_but_not_output1(tmp_path):
    config, config_path = make_config(tmp_path, snp_sets={"max_rsids_per_target_for_evidence": 1})
    wf = Workflow(config, config_path)
    results = wf.run_all(llm_client=FakeSGLang(config.llm), ncbi_client=FakeNcbi())
    assert results["snp_sets"]["target_counts"]["Hyperlipidemia"] == 2           # Output 1 complete
    assert results["pmc"]["searches"]["target_rsid_pairs"] == 3                 # 1 per target
    art = config.state.work_dir / "artifacts"
    hl = json.loads(next((art / "export").glob("T0001_*.json")).read_text())
    prov = json.loads((art / "export/provenance/T0001.json").read_text())
    assert set(hl) == {"rs100", "rs300"}
    assert len(prov["rsids_not_searched"]) == 1 and hl[prov["rsids_not_searched"][0]] == {}


def test_unavailable_documents_are_excluded_not_fatal(tmp_path):
    """Three-highs run: 3 of 22,068 PMC records answered EFetch with HTTP 400 and the whole run stopped."""
    config, config_path = make_config(tmp_path, ncbi={"max_unavailable_document_fraction": 0.5})
    wf = Workflow(config, config_path)
    results = wf.run_all(llm_client=FakeSGLang(config.llm), ncbi_client=FakeNcbi(unavailable={"PMC1002"}))
    art = config.state.work_dir / "artifacts"
    docs = results["pmc"]["documents"]
    assert docs["unavailable"] == 1 and docs["failed"] == 0
    un = json.loads((art / "pmc/unavailable_documents.json").read_text())["documents"]
    assert un[0]["pmcid"] == "PMC1002" and un[0]["http_status"] == 400 and un[0]["target_rsid_pairs_affected"] == 1
    scope = results["extraction"]["scope"]
    assert scope["excluded"] == {"document_unavailable": 1, "rsid_not_in_article": 4}
    assert results["extraction"]["failed"] == 0
    hl = json.loads(next((art / "export").glob("T0001_*.json")).read_text())
    assert all("PMC1002" not in v["URL"] for studies in hl.values() for v in studies.values())
    report = json.loads((art / "report/metrics.json").read_text())
    assert report["pmc"]["unavailable_documents"] == 1
    assert report["pmc"]["study_tasks"] == report["pmc"]["candidate_study_tasks"] - 5


def test_systemic_unavailability_still_stops(tmp_path):
    config, config_path = make_config(tmp_path)
    ncbi = FakeNcbi(unavailable={f"PMC{n}" for n in range(1000, 4000)})
    import pytest
    with pytest.raises(RuntimeError, match="max_unavailable_document_fraction"):
        Workflow(config, config_path).run_all(llm_client=FakeSGLang(config.llm), ncbi_client=ncbi)


def test_scope_settings_plan_and_task_guard(tmp_path):
    # 0.2.x configs carry `article_source: target_query`; it is accepted (it is now the only behaviour).
    config, config_path = make_config(tmp_path, evidence={"article_source": "target_query", "max_tasks": 100,
                                                          "max_articles_per_pair": 1})
    wf = Workflow(config, config_path)
    results = wf.run_all(llm_client=FakeSGLang(config.llm), ncbi_client=FakeNcbi())
    scope = results["extraction"]["scope"]
    # 4 pairs x 3 hits: one per pair never mentions the rsID, then the newest of the remaining two is kept.
    assert scope["candidate_tasks"] == 12
    assert scope["tasks_in_scope"] == 4 and scope["excluded"] == {"rsid_not_in_article": 4, "per_pair_cap": 4}
    art = config.state.work_dir / "artifacts"
    kept = list(iter_parquet_rows(art / "extraction/study_pairs.parquet"))
    assert all(r["pmcid"].endswith("2") and r["rsid_mentions"] >= 1 for r in kept)

    plan = wf.plan()
    assert plan["candidate_tasks"] == 12 and plan["eligible_tasks"] == 8
    assert plan["excluded_before_caps"] == {"rsid_not_in_article": 4}
    assert [c["tasks"] for c in plan["grid"][0]["cells"]] == [8, 8, 8]          # all / <=5 / <=3 per pair
    assert [c["tasks"] for c in plan["grid"][-1]["cells"]] == [8, 8, 8]         # top 50 rsIDs = all of them here
    assert plan["tasks_per_hour"] and "hours" in plan["grid"][0]["cells"][0]
    md = (art / "report/extraction_plan.md").read_text()
    assert "does not mention the rsID: 4" in md and "eligible: 8 tasks" in md

    del wf  # release the work-dir lock before opening a second coordinator
    import gc
    gc.collect()
    config2, path2 = make_config(tmp_path, evidence={"max_tasks": 3})
    import pytest
    with pytest.raises(RuntimeError, match="evidence.max_tasks"):
        Workflow(config2, path2).extract(FakeSGLang(config2.llm))
    with pytest.raises(ValueError, match="article_source was removed"):
        make_config(tmp_path, evidence={"article_source": "any"})


class RewordingSGLang(FakeSGLang):
    """Quotes like GPT-OSS did in the three-highs run: lower-cased and re-punctuated, or paraphrased."""

    def complete_once(self, **kwargs):
        result = super().complete_once(**kwargs)
        data = json.loads(result.content)
        quote = data.get("association_assessment", {}).get("main_result_quote")
        if quote:
            if data["rsid"] == "rs100":
                quote = "the paper says " + data["rsid"] + " changed lipid levels in some way"   # paraphrase
            else:
                quote = quote[0].lower() + quote[1:].rstrip(".")                                 # presentation only
            data["association_assessment"]["main_result_quote"] = quote
            result = dataclasses.replace(result, content=json.dumps(data))
        return result


def test_quote_mismatch_keeps_the_extraction_without_retrying(tmp_path):
    config, config_path = make_config(tmp_path)
    wf = Workflow(config, config_path)
    llm = RewordingSGLang(config.llm)
    results = wf.run_all(llm_client=llm, ncbi_client=FakeNcbi())
    art = config.state.work_dir / "artifacts"
    assert results["extraction"]["failed"] == 0
    assert llm.calls["extraction"] == results["extraction"]["tasks"]       # one model call per task, no retries

    payloads = [json.loads(p.read_text()) for p in (art / "extraction/raw").rglob("*.json")]
    by_status = {}
    for p in payloads:
        by_status.setdefault(p["quote_check"]["status"], []).append(p)
    assert set(by_status) == {"normalized", "unverified"}
    for p in by_status["unverified"]:
        assert p["rsid"] == "rs100" and p["review"]["association_assessment"]["main_result_quote"] is None
        assert p["quote_check"]["model_quote"].startswith("the paper says")
    for p in by_status["normalized"]:
        assert p["review"]["association_assessment"]["main_result_quote"].startswith("The ")   # article text

    review = list(csv.DictReader((art / "review/evidence_review.csv").open()))
    assert {r["quote_status"] for r in review} == {"normalized", "unverified"}
    assert all(r["model_quote"] for r in review)                            # differs from the stored quote
    report = json.loads((art / "report/metrics.json").read_text())
    assert set(report["extraction"]["quote_status"]) == {"normalized", "unverified"}
