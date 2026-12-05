# Data specification

Figures: [`blog/figures/data1_gwas_input.svg`](blog/figures/data1_gwas_input.svg) (input) and [`blog/figures/data2_evidence_model.svg`](blog/figures/data2_evidence_model.svg) (curated evidence, ER model). Authoritative schemas: `src/gwas_pmc/schemas/` (LLM outputs) and the Parquet schemas written by each stage.

Field origin: **code** = deterministic, **LLM** = model-written and validated, **expert** = reviewer input, **source** = copied from the input.

## Input: GWAS Catalog association table

One row = one variant–trait association reported by one study (GCST). 38 columns per row.

| Role | Columns | Use |
|---|---|---|
| Row filter | `P-VALUE`, `SNPS`, `MERGED`, `SNP_ID_CURRENT`, `STUDY ACCESSION` | p ≤ 5×10⁻⁸; exactly one rsID (merged IDs canonicalised); ≥ 4 distinct GCST per rsID |
| LLM input | `DISEASE/TRAIT` | the only text sent to trait classification |
| Annotation | `CHR_ID`, `CHR_POS`, `MAPPED_GENE`, `SNP_GENE_IDS`, `UPSTREAM_/DOWNSTREAM_GENE_ID`, `…_DISTANCE`, `CONTEXT`, `INTERGENIC`, `REGION`, `REPORTED GENE(S)` | GRCh38 position, Ensembl genes → gene buckets |
| Allele check | `STRONGEST SNP-RISK ALLELE`, `RISK ALLELE FREQUENCY`, `OR or BETA` | per-target Catalog risk alleles for the review sheet |
| Provenance | `PUBMEDID`, `STUDY`, `FIRST AUTHOR`, `DATE`, `MAPPED_TRAIT`, `MAPPED_TRAIT_URI` | carried to `associations.parquet` |
| Dropped | 11 others (journal, link, sample sizes, platform, CNV, text duplicates…) | — |

Every excluded row is written to `gwas/exclusions.parquet` with its reason.

## Output 1: target-associated variant sets

| Entity / file | Key | Fields (origin) |
|---|---|---|
| `TARGET_TRAIT` (`snp_sets/targets.json`) | `target_id` | name, definition (expert), search_term (expert) |
| `TRAIT_VOTE` (`classification/votes.parquet`) | `gwas_trait`, `target_id` | per run: confidence, rationale (LLM) and batch key; votes, kept (code). Every label proposed by at least one run; analysis and provenance only |
| `TRAIT_MATCH` (`classification/results.parquet`, `review/classification_review.csv`) | `gwas_trait`, `target_id` | kept labels only: votes (code), confidence = lowest among the agreeing runs, rationale of the first agreeing run (LLM), n_rsids / n_studies (code), expert_decision, expert_note (expert) |
| `TARGET_VARIANT` (`snp_sets/snp_sets.parquet`) | `target_id`, `rsid` | matching_gwas_traits, supporting_gwas_study_accessions, n_supporting_rows, n_target_supporting_studies (code) |
| `VARIANT` (`annotation/variant_annotation.parquet`) | `rsid` | chrom, pos_grch38, mapping, gene_ids, gene_names, gwas_risk_alleles, covered_by (code) |
| gene buckets (`annotation/gene_bucket_scheme.tsv.gz`, `gene_buckets.tsv`, `selected_regions*.bed`) | `gene_id` / region | bucket_start0, bucket_end (0-based half-open), selected, target_ids (code) |

## Output 2: structured study evidence

| Entity / file | Key | Fields (origin) |
|---|---|---|
| `ARTICLE` (PMC cache, `*.jats-evidence-v2.json`) | `pmcid` | pmid, title, journal, year, source_xml_sha256 (source/code) |
| `STUDY_EXTRACTION` (`extraction/raw/…json`, `export/T000x_<trait>.json`) | `target_id`, `rsid`, `pmcid` | study_design, association_assessment.{status, effect, p-value, direction, replication, main_result_quote}, methods_and_population, clinical_relevance, quality_and_bias, patient_education_suitability (LLM, schema `study_extraction.v1`); quote_check.{status, model_quote, score, article_offset} and the stored main_result_quote, which is always article text or null (code); kept + predicates (code); rsid_mentions (code), prompt_hash, model, attempts (code) |
| `ALLELE_FINDING` (`export/allele_findings.jsonl`) | `target_id`, `rsid`, `pmcid`, `allele` | allele_role, finding, plain_language (LLM); direction, suitability, quote, url (copied from the extraction); catalog_risk_alleles, allele_check (code) |
| review (`review/evidence_review.csv`) | `target_id`, `rsid`, `pmcid` | one row per filter decision; quote_status, model_quote (code); expert_decision, expert_note (expert) |

## Quality checks and acceptance rules

Kinds: **retry** = the model answer is rejected and the request runs again from the clean prompt; **exclude** = the record is dropped deterministically and counted; **flag** = kept and marked for reviewers. Counts for every check are in `report/quality.json`.

| Stage | Check | Kind | Recorded in |
|---|---|---|---|
| Config | secrets not pasted into `*_env`; valid targets; vote settings (`min_votes ≤ replicates`, temperature > 0) | refuse to start | error |
| Stage 0 | p ≤ 5×10⁻⁸ and valid; one valid rsID (merged → current); trait and GCST present; ≥ 4 distinct GWAS studies | exclude | `gwas/stats.json`, `gwas/exclusions.parquet` |
| Classification answer | token budget → transport → complete answer → JSON → strict schema → semantic (every batch ID once, known targets, no duplicates) | retry | ledger attempt `failed_check` |
| Classification vote | label kept with ≥ `min_votes` of `replicates` runs (2 of 3) | exclude (analysis copy kept) | `classification/votes.parquet`, `votes_summary.json` |
| Output 1 | expert include/exclude (conflicts and unknown traits/targets rejected) | include / exclude | `snp_sets/selection.json`, review sheet |
| PMC | XML parses, PMCID matches; NCBI refusals (≤ 1 %, else stop) | exclude | `pmc/unavailable_documents.json` |
| Extraction scope | pair in current Output 1 (and searched); article available; parsed text mentions the rsID; rsID and per-pair caps | exclude | `extraction/study_scope.json` |
| Extraction answer | parsed text from the current parser; article fits the context; transport → complete answer → JSON → strict schema → semantic (rsID and topic echo, notes ≤ 150 words) | stop / exclude / retry | ledger, `extraction/exceeds_context.json` |
| Quote | located verbatim / normalized / snapped (numbers, rsIDs, alleles, direction and negation unchanged) or set to null | flag | payload `quote_check`, review sheet |
| Filter | status relevant ∧ substitution ∧ ≥ 1 allele | exclude | `filter/decisions.parquet` (recomputed by export) |
| Export | every in-scope task succeeded or excluded as too long; allele/strand check against Catalog risk alleles | stop / flag | error, `allele_check` |

## Lineage: from an exported record back to its sources

```text
export/T000x_<trait>.json  record (rsID, study)
 └─ export/provenance/T000x.json
     ├─ retained_studies[]  task_key = target:rsID:PMCID
     │    source       source_xml_sha256, parser_version, parsed_article_sha256, rsid_mentions_in_article
     │    model_answer prompt_hash, attempt, raw_response (+ sha256), extraction_output_sha256
     │    checks       schema, semantic, quote, filter conditions, allele_check
     │    → ledger attempts (all tries, archived history) · extraction/raw/… payload · cache/pmc/xml/<PMCID>.xml
     ├─ searches_by_rsid    PMC query, hits, truncation
     └─ output1_by_rsid     GWAS traits behind the rsID, each kept by the vote ("2/3") or by an expert
          → classification/votes.parquet (each run's answer and batch key) → classification/batches/<key>.json
          → snp_sets/snp_sets.parquet (supporting GCST accessions) → gwas/associations.parquet
```

## Runtime interface (RAG workstream)

```text
request:  {"topic": str, "message": str, "variants": list[str]}   # variants like "rs123-AT"
lookup:   topic → rsid → allele ∈ genotype  over allele_findings.jsonl
response: str
```

`gwas-pmc lookup` implements the same matching rule for testing. Alleles are compared as written in the article; strand is flagged (`allele_check`), not converted.
