# Implemented workflow contract

This document records the semantic contract implemented by version 0.2.0. Changes from 0.1.0 are listed in `CHANGELOG.md`.

## Stage 0 — GWAS initialization

Input is one GWAS Catalog TSV/TXT member inside the configured tar archive. Required columns are `P-VALUE`, `SNPS`, `DISEASE/TRAIT`, the configured study-ID column (default `STUDY ACCESSION`), and, when merge canonicalization is enabled, `MERGED` plus `SNP_ID_CURRENT`.

A row is prefilter-eligible only if its p-value is finite and `<= p_value_max`, `SNPS` denotes exactly one valid rsID, the trait is non-empty, and the distinct-study ID is non-empty. Multi-variant rows are excluded rather than split. Merged rsIDs are canonicalized before distinct-study counting. The global per-rsID count is `COUNT(DISTINCT STUDY ACCESSION)` and must meet the configured `min_distinct_studies_per_rsid` (default 4).

## Stage 1/2 — SGLang + trait classification

SGLang is an external OpenAI-compatible service. The workflow verifies the endpoint and uses the configured model/tokenizer/context. Unique qualifying GWAS trait descriptions are deterministically batched. Nominal batches are split further when the actual tokenizer/chat-template count would not fit the configured context/output budget.

Targets are configured as a name, an optional short expert-written definition (screening intent, not an include/exclude rule list) and an optional PMC search term. Target IDs (`T0001`…) follow configuration order.

Classification is multi-label. Each batch item is presented with a positional ID (`G001`…); the model answers by ID and never copies trait text. Every input ID must appear exactly once, target IDs must be from the supplied target set, duplicate target matches are invalid, and `matches=[]` is valid. Exact trait strings are re-attached from the batch plan.

**Majority vote.** Every trait is classified in `llm.classification.replicates` independent runs (default 3) and a (trait, target) label is kept only when at least `llm.classification.min_votes` runs (default 2) propose it. Run 1 uses alphabetical order (it is the original single run, so its finished batches are reused). Run r > 1 orders the traits by `sha256("replicate-r\n" + trait)` and cuts batches again, so each trait is judged in a different batch, at a different position and next to different traits; the order is random-looking but reproducible from the trait text alone. Runs are independent samples only with `llm.temperature > 0` (validated). Every run of every batch must succeed before votes are counted. `classification/votes.parquet` keeps every proposed label with each run's confidence, rationale and batch key (analysis and provenance); `classification/results.parquet` holds only the kept labels (lowest confidence and first rationale among the runs that proposed it) and is the only classification input to Output 1. Discarded labels never reach later stages. `classification/votes_summary.json` records the agreement statistics.

Token counting uses the configured tokenizer's chat template and counts `input_ids` (transformers 4.x returns a list, 5.x a `BatchEncoding`). A response whose `finish_reason` is `length`, or whose final content is null/empty, is a failed model attempt (`IncompleteCompletionError`) with usage recorded; it is retried from the clean prompt and never passed to JSON repair. Stage-specific request fields (e.g. `reasoning_effort`) come from `llm.<stage>.extra_request_body` merged over `llm.extra_request_body`.

## Stage 3 — SNP sets

A (GWAS trait, target) pair is accepted when the classification vote kept it, unless an expert decision in `snp_sets.overrides_csv` says `exclude`; an expert `include` adds a pair the vote did not keep. (`snp_sets.min_confidence` was retired in 0.4.0.) Unknown traits/targets in the override file are errors. Accepted traits are joined back to qualifying associations. One canonical rsID may belong to several target traits. Target-specific supporting GWAS trait strings and GCST accessions are retained as provenance, but the global ≥N study threshold is not reapplied target-specifically.

The stage writes `review/classification_review.csv` (one row per vote-kept or overridden pair, with `llm_votes` such as `2/3`, rsID/study counts and empty `expert_decision`/`expert_note` columns) and `snp_sets/selection.json` (vote rule, override file hash, decision counts).

## Stage 3b — Output 1 annotation (deterministic)

For every Output 1 rsID: GRCh38 position (most frequent `CHR_ID`/`CHR_POS` across qualifying rows; conflicts flagged), Ensembl genes (`SNP_GENE_IDS` when the variant is inside a gene, otherwise the Catalog's upstream/downstream genes), and Catalog risk alleles.

With `annotation.gene_gtf`, a gene bucket is the gene body ± `flank_bp` (0-based half-open, clipped to the chromosome). Every positioned rsID must be covered: if none of its selected gene buckets contains it, it gets a variant window `pos ± flank_bp`. Under `intergenic_policy: variant_window` (default) a flanking gene's bucket is selected only when it already contains the variant; `flanking_gene_buckets` always selects both flanking genes. Overlapping/touching intervals are merged into BED regions (union and per target). rsIDs without a Catalog position (`no_position`, mostly indels) or on a chromosome outside `annotation.chromosomes` (`chrom_not_in_scope`) cannot be placed; they are counted as `rsids_not_in_any_region` and listed in `annotation/uncovered_rsids.tsv`. Scope fractions: `fraction_of_genome_bp` = all selected bp / GRCh38 length of the configured chromosomes; `fraction_of_gene_buckets` and `fraction_of_gene_bucket_bp` compare the selected gene buckets only (variant windows excluded, reported as `variant_window_bp_outside_gene_buckets`) with all in-scope GTF genes ± flank. They describe selection scope only. GENCODE `_PAR_Y` gene records are skipped.

The stage also writes `annotation/target_risk_alleles.parquet`: Catalog risk alleles per (target, rsID), restricted to the GWAS traits that matched that target (used by the export's allele check).

## Stage 4 — PMC

For every target-trait × rsID pair, one ESearch task: `<search_term> AND rsID` (search term defaults to the target name; multi-word terms are parenthesised). 0.2.x also ran an rsID-only search; it was removed in 0.3.0 so that every candidate article is tied to the target by its own terms.

When `snp_sets.max_rsids_per_target_for_evidence` is set, only the N rsIDs per target with the most supporting GWAS studies (ties: more supporting rows, then rsID number) enter this stage; the selection is written to `pmc/evidence_scope.json`. Output 1 and the annotation stage are never capped.

The configured search-result limit (default 30) keeps the first hits NCBI returns. `truncated=true` whenever the ESearch total exceeds the number returned under the configured limit.

After fetching and parsing, every candidate (rsID, PMCID) is checked against the parsed article text: the number of whole-token mentions of the rsID (case-insensitive, `rs 123` allowed, `rs1234` never matches `rs123`) is written to `pmc/rsid_mentions.parquet`, recomputed only when the parsed text changes.

PMC XML is fetched once per PMCID into a shared cache. A document NCBI permanently refuses (EFetch HTTP 4xx other than 408/429) or whose XML has no parseable article is *unavailable*: recorded with its reason in `pmc/unavailable_documents.json` and excluded from extraction. The stage fails only for transient failures that exhausted retries, or when unavailable documents exceed `ncbi.max_unavailable_document_fraction`. Error text never contains NCBI credentials. NCBI requests use explicit connect/read timeouts, rate limiting, exponential backoff, transient-status retries, and `Retry-After` when present.

## Stage 5 — extraction

The extraction scope is selected deterministically from the PMC candidates before any LLM call. It first checks that `pmc` searched every (target, rsID) pair the current Output 1 needs (otherwise it stops: run `pmc`), and drops candidates whose pair is no longer in Output 1 (`not_in_output1`). Then, in this order: (1) available documents only; (2) the parsed article text mentions the rsID; (3) optionally the best-replicated N rsIDs per target (`snp_sets.max_rsids_per_target_for_evidence`, ranked among rsIDs that still have an eligible article); (4) optionally at most N articles per pair, newest PMCID first (`evidence.max_articles_per_pair`). The result is `extraction/study_pairs.parquet` (+ `study_scope.json` with exclusion counts); filter and export read the same file. `evidence.max_tasks` refuses to start an oversized run. `gwas-pmc plan` reports task counts for a grid of these settings.

Each target-trait × rsID × PMCID is an independent checkpointed task containing exactly one parsed article. The parser retains evidence-bearing tables/captions and disclosure material and omits references.

Before inference, the same tokenizer/chat template as the configured model counts the complete message. Maximum output tokens are:

```text
min(output_token_cap,
    context_window - actual_input_tokens - context_safety_margin)
```

If this is less than `minimum_output_tokens`, the task fails explicitly without sending a request.

The prompt includes the target's expert definition; `relevant` means the article directly tests the rsID against the topic or a phenotype covered by the definition. Allele letters are reported as the article states them (no strand conversion).

Strict JSON parsing is attempted first. `json_repair` is syntax fallback only. The resulting object must pass the authoritative Pydantic schema and semantic checks. Any invalid model output is retried by reconstructing the original clean prompt from immutable task inputs; invalid responses/errors are never added to the retry conversation.

## Stage 6 — deterministic filter

No LLM is invoked. An extraction is retained iff all are true:

- `association_assessment.status == "relevant"`
- `association_assessment.variant_type == "substitution"`
- `association_assessment.allele_details` is non-empty

All three predicates are persisted separately in the decision artifact.

## Stage 7 — export

One compatibility JSON is written per target trait. The outer organization is `rsID -> study-title -> extraction wrapper`. Every qualifying target-trait rsID remains present even when it has no retained studies; per-target provenance lists rsIDs that were not searched because of the evidence cap. PMCID is the internal identity; duplicate titles are disambiguated with PMCID.

The stage also writes `export/allele_findings.jsonl` (one line per retained topic × rsID × allele, the shape used for genotype matching) and `review/evidence_review.csv` (every filter decision, with an `allele_check` flag: `consistent`, `partial`, `possible_strand_flip`, `no_overlap`, `no_catalog_allele`, `no_alleles`). The flag is a heuristic for reviewers; A/T and C/G variants are strand-ambiguous.

Export always recomputes the deterministic filter first, so it never combines a stale decision file with newer extractions. Unless explicitly configured otherwise, incomplete or failed extraction work blocks final export (articles longer than the model context are excluded, not failures).

`export/provenance/T000x.json` traces every exported record: `output1_by_rsid` (the GWAS traits behind each rsID and whether each label was kept by the vote, e.g. `2/3`, or added by an expert) and `retained_studies` (task key; source XML, parser version, parsed-text hash and rsID mentions; prompt hash, attempt, raw model response path and hash; and the result of every check: schema, semantic, quote status, the three filter conditions, allele check).

## Report

`report` reads the artifacts and the ledger (never recomputes by hand) and writes `report/metrics.json` and `report/metrics.md`: Stage 0 funnel, LLM screen results by target and confidence, Output 1 sizes, annotation scope, PMC search/fetch statistics, extraction attempts/tokens/wall-clock/throughput, filter predicates and Output 2 sizes. `run` writes the report even when a stage fails, so partial runs are measurable.

It also writes `report/quality.json` and a "Quality controls" section (see `docs/DATA_SPEC.md`, *Quality checks*): pass/fail counts for every model-answer check per LLM stage, the classification vote (labels by votes, kept/discarded, run agreement, effect on Output 1 compared with run 1 alone) and the evidence acceptance funnel. Only the attempts and tasks behind the current outputs are counted.

## Retrying terminal failures

`--retry-failed` resets failed tasks of the stage being run to `pending` with a fresh attempt budget. Their attempt rows move to `archived_attempts` and their raw-response/error files are renamed with an `.archived-<timestamp>` suffix. The same archiving happens when a task's input fingerprint changes (e.g. a new prompt version), so earlier attempts are never deleted or overwritten. The report counts archived attempts in tokens and errors; "first-attempt success" excludes tasks with archived history; LLM-stage wall clock is the union of attempt intervals, so idle gaps between sessions are not counted.
