"""Shared synthetic fixtures: a tiny GWAS Catalog archive, GTF, fake SGLang and fake NCBI clients."""
from __future__ import annotations

import io
import json
import re
import tarfile
from pathlib import Path

from gwas_pmc.llm.client import CompletionResult, SGLangClient
from gwas_pmc.pmc.client import SearchResult

CATALOG_COLUMNS = [
    "DATE ADDED TO CATALOG", "PUBMEDID", "FIRST AUTHOR", "DATE", "JOURNAL", "LINK", "STUDY", "DISEASE/TRAIT",
    "INITIAL SAMPLE SIZE", "REPLICATION SAMPLE SIZE", "REGION", "CHR_ID", "CHR_POS", "REPORTED GENE(S)",
    "MAPPED_GENE", "UPSTREAM_GENE_ID", "DOWNSTREAM_GENE_ID", "SNP_GENE_IDS", "UPSTREAM_GENE_DISTANCE",
    "DOWNSTREAM_GENE_DISTANCE", "STRONGEST SNP-RISK ALLELE", "SNPS", "MERGED", "SNP_ID_CURRENT", "CONTEXT",
    "INTERGENIC", "RISK ALLELE FREQUENCY", "P-VALUE", "PVALUE_MLOG", "P-VALUE (TEXT)", "OR or BETA",
    "95% CI (TEXT)", "PLATFORM [SNPS PASSING QC]", "CNV", "MAPPED_TRAIT", "MAPPED_TRAIT_URI", "STUDY ACCESSION",
    "GENOTYPING TECHNOLOGY",
]

# rsid -> (chr, pos, within-gene IDs, upstream, downstream, risk allele, traits)
VARIANTS = {
    "rs100": ("1", 1_050_000, "ENSG00000000001", "", "", "T", ["LDL cholesterol levels"]),
    "rs200": ("1", 1_500_000, "", "ENSG00000000001", "ENSG00000000002", "A", ["Systolic blood pressure"]),
    "rs300": ("2", 5_000_000, "ENSG00000000003", "", "", "C", ["Fasting glucose", "LDL cholesterol levels"]),
    "rs400": ("2", 9_000_000, "ENSG00000000004", "", "", "G", ["Height"]),
    "rs500": ("3", 100, "", "", "", "A", ["LDL cholesterol levels"]),  # only 3 studies -> excluded
}

GTF = """#!genome-build GRCh38
1\tensembl\tgene\t1000001\t1100000\t.\t+\t.\tgene_id "ENSG00000000001"; gene_version "1"; gene_name "GENEA"; gene_biotype "protein_coding";
1\tensembl\ttranscript\t1000001\t1100000\t.\t+\t.\tgene_id "ENSG00000000001"; transcript_id "ENST1";
1\tensembl\tgene\t2000001\t2050000\t.\t-\t.\tgene_id "ENSG00000000002"; gene_name "GENEB"; gene_biotype "lncRNA";
2\tensembl\tgene\t4990001\t5010000\t.\t+\t.\tgene_id "ENSG00000000003"; gene_name "GENEC"; gene_biotype "protein_coding";
2\tensembl\tgene\t8000001\t9500000\t.\t+\t.\tgene_id "ENSG00000000004"; gene_name "GENED"; gene_biotype "protein_coding";
3\tensembl\tgene\t10000001\t10001000\t.\t+\t.\tgene_id "ENSG00000000005"; gene_name "GENEE"; gene_biotype "protein_coding";
"""


def catalog_rows() -> list[dict]:
    rows = []
    for rsid, (chrom, pos, within, up, down, risk, traits) in VARIANTS.items():
        n_studies = 3 if rsid == "rs500" else 4
        for trait in traits:
            for s in range(n_studies):
                row = {c: "" for c in CATALOG_COLUMNS}
                row.update({
                    "PUBMEDID": str(1000 + s), "FIRST AUTHOR": "Doe J", "DATE": "2020-01-01", "STUDY": f"Study {s}",
                    "DISEASE/TRAIT": trait, "CHR_ID": chrom, "CHR_POS": str(pos), "MAPPED_GENE": "GENE",
                    "SNP_GENE_IDS": within, "UPSTREAM_GENE_ID": up, "DOWNSTREAM_GENE_ID": down,
                    "UPSTREAM_GENE_DISTANCE": "450000" if up else "", "DOWNSTREAM_GENE_DISTANCE": "500000" if down else "",
                    "STRONGEST SNP-RISK ALLELE": f"{rsid}-{risk}", "SNPS": rsid, "MERGED": "0", "SNP_ID_CURRENT": rsid[2:],
                    "CONTEXT": "intron_variant", "P-VALUE": "1E-10", "STUDY ACCESSION": f"GCST{s:06d}",
                })
                rows.append(row)
    # A haplotype row and a non-significant row to exercise exclusions.
    extra = {c: "" for c in CATALOG_COLUMNS}
    extra.update({"DISEASE/TRAIT": "Triglycerides", "SNPS": "rs100 x rs200", "P-VALUE": "1E-9", "STUDY ACCESSION": "GCST999999"})
    rows.append(extra)
    weak = dict(rows[0]); weak["P-VALUE"] = "0.01"
    rows.append(weak)
    return rows


def write_catalog_archive(path: Path) -> Path:
    buf = io.StringIO()
    buf.write("\t".join(CATALOG_COLUMNS) + "\n")
    for r in catalog_rows():
        buf.write("\t".join(r[c] for c in CATALOG_COLUMNS) + "\n")
    data = buf.getvalue().encode("utf-8")
    with tarfile.open(path, "w:xz") as tf:
        info = tarfile.TarInfo("gwas_catalog_test_associations.tsv")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    return path


def write_gtf(path: Path) -> Path:
    path.write_text(GTF, encoding="utf-8")
    return path


KEYWORDS = {"cholesterol": "T0001", "blood pressure": "T0002", "glucose": "T0003"}


class FakeSGLang(SGLangClient):
    """Real budget logic, fake transport. Answers classification and extraction prompts deterministically."""

    def __init__(self, config):
        super().__init__(config)
        self.calls = {"classification": 0, "extraction": 0}
        self.bodies = []

    def preflight(self):
        return {"configured_model": self.config.model, "served_model_ids": [self.config.model]}

    def tokenizer_metadata(self):
        return {"name_or_path": "fake"}

    def count_chat_tokens(self, messages):
        return sum(len(m["content"]) for m in messages) // 4

    def complete_once(self, *, messages, max_tokens, input_tokens=None, response_schema=None,
                      transport_attempts=None, extra_request_body=None):
        prompt = messages[0]["content"]
        self.bodies.append(extra_request_body)
        if "GWAS TRAITS TO CLASSIFY" in prompt:
            self.calls["classification"] += 1
            block = prompt.split("GWAS TRAITS TO CLASSIFY (each has a short id):", 1)[1].split("Return JSON only", 1)[0]
            items = json.loads(block.strip())
            out = []
            for it in items:
                matches = [
                    {"target_id": tid, "confidence": "high", "rationale": f"mentions {kw}"}
                    for kw, tid in KEYWORDS.items() if kw in it["gwas_trait"].lower()
                ]
                out.append({"id": it["id"], "matches": matches})
            content = json.dumps({"items": out})
        else:
            self.calls["extraction"] += 1
            rsid = re.search(r"variant identifier (rs\d+)", prompt).group(1)
            topic = re.search(r'The topic field must be exactly "([^"]+)"', prompt).group(1)
            m = re.search(r"The ([ACGT]) allele of " + rsid + r" was associated with [^.]+\.", prompt)
            content = json.dumps(extraction_payload(rsid, topic, m.group(1) if m else None, m.group(0) if m else None))
        usage = {"prompt_tokens": self.count_chat_tokens(messages), "completion_tokens": len(content) // 4}
        return CompletionResult(content, {"usage": usage}, input_tokens or 0, max_tokens, "stop")


def extraction_payload(rsid: str, topic: str, allele: str | None, quote: str | None) -> dict:
    return {
        "rsid": rsid, "topic": topic, "study_design": "cohort", "primary_objective": "Test association.",
        "association_assessment": {
            "study_summary": "Summary.", "relevance_to_topic": "Direct.",
            "status": "relevant" if allele else "none",
            "primary_test_method": "linear regression", "primary_p_value": "1e-9",
            "effect_size_measure": "beta", "effect_size_value": "0.1", "effect_size_ci": "not_reported",
            "direction_of_effect": "risk_increasing", "strength_of_effect": "weak",
            "multiple_testing_correction": "genome_wide_threshold",
            "replication": {"replicated": "no", "replication_description": "None."},
            "variant_type": "substitution", "reference_allele": "not_reported", "alternative_allele": "not_reported",
            "allele_details": ([{"allele": allele, "role": "unspecified", "biological_or_phenotypic_effect": "Higher level.",
                                 "patient_friendly_explanation": f"People with the {allele} allele had slightly higher levels in this study."}]
                               if allele else []),
            "main_result_quote": quote,
        },
        "methods_and_population": {
            "total_sample_size": 5000, "num_cases": None, "num_controls": None, "population_description": "Adults.",
            "ancestry": ["east_asian"], "recruitment_setting": "biobank", "phenotype_definition": "Measured.",
            "covariates_adjusted_for": ["age", "sex"], "gene_environment_factors_mentioned": "no",
            "gene_environment_summary": "None.",
        },
        "clinical_relevance": {
            "clinical_significance": "minimal", "clinical_significance_explanation": "None claimed.",
            "absolute_risk_information": "not_reported", "guideline_or_clinical_use_mentioned": "no",
            "guideline_details": "not_reported", "impact_on_management": {"described": "no", "description": "None."},
        },
        "quality_and_bias": {
            "main_limitations_reported": ["Cross-sectional."], "limitations_acknowledged": "yes",
            "sample_size_adequacy": "moderate", "risk_of_bias_overall": "some_concerns", "funding_sources": "Public.",
            "conflicts_of_interest_present": "no", "conflicts_of_interest_summary": "None.",
        },
        "patient_education_suitability": {
            "suitability_rating": "use_with_caution", "suitability_rationale": "Single study.",
            "risk_communication_quality": "acceptable", "risk_communication_examples": [],
            "recommended_use_in_patient_material": "careful_explanation_needed",
        },
        "notes_for_human_reviewer": None,
    }


def article_xml(pmcid: str, rsid: str, allele: str = "T", mention: bool = True) -> bytes:
    num = pmcid[3:]
    if mention:
        abstract = f"The {allele} allele of {rsid} was associated with higher levels in adults."
        results, refs = f"We genotyped {rsid}.", ""
    else:  # the rsID appears only in the reference list, which the parser drops
        abstract = "Lipid levels were measured in adults."
        results = "We genotyped several variants."
        refs = f"<back><ref-list><ref id='r1'><mixed-citation>Earlier study of {rsid}.</mixed-citation></ref></ref-list></back>"
    return f"""<?xml version="1.0"?>
<pmc-articleset><article><front><journal-meta><journal-title>Test Journal</journal-title></journal-meta>
<article-meta><article-id pub-id-type="pmc">{pmcid}</article-id><article-id pub-id-type="pmid">9{num}</article-id>
<title-group><article-title>Variant study {num}</article-title></title-group>
<pub-date pub-type="epub"><year>2024</year></pub-date>
<abstract><p>{abstract}</p></abstract></article-meta></front>
<body><sec><title>Results</title><p>{results}</p></sec></body>{refs}</article></pmc-articleset>""".encode()


class FakeNcbi:
    """Each '<search_term> AND rsID' search returns three articles: ...1 reports the T allele, ...2 the A allele,
    ...3 cites the rsID only in its reference list (removed by the parser, so the task is filtered out).

    PMCIDs listed in `unavailable` answer EFetch with HTTP 400, like NCBI does for some records.
    """

    def __init__(self, unavailable: set[str] | None = None):
        self.queries = []
        self.registry: dict[str, str] = {}
        self.unavailable = unavailable or set()

    def search_pmc(self, query, *, limit=None):
        self.queries.append(query)
        rsid = re.search(r"rs\d+", query).group(0)
        base = int(rsid[2:]) * 10
        ids = [f"PMC{base + 1}", f"PMC{base + 2}", f"PMC{base + 3}"]
        for p in ids:
            self.registry[p] = rsid
        return SearchResult(query=query, pmcids=ids, total_count=len(ids) + (40 if rsid == "rs100" else 0),
                            returned_count=len(ids), limit=limit, truncated=rsid == "rs100")

    def fetch_pmc_xml(self, pmcid):
        if pmcid in self.unavailable:
            import requests

            resp = requests.Response()
            resp.status_code = 400
            from gwas_pmc.pmc.client import NcbiHTTPError
            raise NcbiHTTPError("400 Client Error: Bad Request for url: https://example/efetch.fcgi?api_key=REDACTED", response=resp)
        rsid = self.registry[pmcid]
        if pmcid.endswith("3"):
            return article_xml(pmcid, rsid, mention=False)
        allele = "T" if pmcid.endswith("1") else "A"
        return article_xml(pmcid, rsid, allele)
