# Changelog

## 0.4.1 — 2026-11-16

Finishing the three-highs run as one clean, reviewable work directory.

### Added
- `docs/REPRODUCE.md`: inputs, how to re-derive the reference outputs (no GPU) or re-run from scratch, where the
  results are, and which scripts produce each analysis.
- `scripts/prune_run.py`: moves files the current outputs do not use (earlier scopes, rsID-only searches, archived
  attempts, older parser versions, stray files) to `<work_dir>.superseded/` and `<cache_dir>.superseded/`, with a
  `moved_files.tsv`; dry run by default, nothing is deleted.

### Changed
- The report's task statistics (LLM stage throughput, PMC tasks, attempt errors) count only the tasks behind the
  current outputs, like the quality section; ledger history is summarised in one line. `failure_summary.json` lists
  only current failed tasks, with over-long articles under `excluded_exceeds_context`.

### Fixed
- A finished task whose output file is missing is recomputed instead of being treated as done.

## 0.4.0 — 2026-11-16

Clearer acceptance rules, a majority vote for trait classification, and quality statistics with record lineage.

### Added
- **2-of-3 majority vote for trait classification.** Every GWAS trait is classified in three independent runs
  (`llm.classification.replicates: 3`); a (trait, target) label enters Output 1 only when at least two runs propose
  it (`min_votes: 2`). Run 1 is the existing alphabetical run (reused); runs 2 and 3 order traits by
  `sha256("replicate-r" + trait)` and re-batch, so each trait gets a different batch, position and neighbours,
  reproducibly. Discarded labels are kept in `classification/votes.parquet` for analysis and never reach later
  stages; the review sheet shows `llm_votes` (e.g. `2/3`) for kept labels.
- **Quality report** (`report/quality.json`, "Quality controls" in `metrics.md`): per LLM stage, the pass/fail count of
  each answer check (token budget, transport, complete answer, JSON, schema, semantic) over the attempts behind the
  current outputs; the vote (labels by votes, kept/discarded, run agreement, Output 1 change vs run 1 alone); the
  evidence acceptance funnel (scope exclusions, context, quote status, filter conditions, allele check).
  Every failed attempt now records the check it failed (`failed_check`).
- **Lineage in `export/provenance/T000x.json`**: `output1_by_rsid` (GWAS traits and their votes or expert decision)
  and, per exported study, the task key, source and parsed-text hashes, prompt hash, raw model response (+ hash),
  attempt, and every check result. `allele_findings.jsonl` carries the task key. `docs/DATA_SPEC.md` lists every
  check and the lineage path.

### Fixed
- Extraction scope checks that `pmc` searched every pair of the current Output 1 (else: run `pmc`) and drops candidates
  whose pair left Output 1. Previously such stale pairs were ranked first by the rsID cap.
- `export` recomputes the deterministic filter instead of trusting a possibly stale `filter/decisions.parquet`.

### Changed
- `snp_sets.min_confidence` is retired (`low` accepted and ignored; other values are an error): the vote and expert
  decisions are the acceptance rule. `llm.temperature` defaults to 1.0 (> 0 is required for independent runs).

## 0.3.1 — 2026-11-09

From the third three-highs run (5,256 tasks: 5,251 succeeded, 5 failed, export blocked). Changing
`minimum_output_tokens` to retry the failures re-ran every finished extraction, and could not have fixed them.

### Fixed
- **Budget settings no longer re-run finished extractions.** `context_window`, `output_token_cap`,
  `minimum_output_tokens` and `context_safety_margin` decide whether a request is sent and how long the answer may be,
  not what a valid answer is; they are no longer part of the extraction task fingerprint.
- **Articles longer than the model context are excluded, not failures.** The 5 failures were prompts of 165k–762k
  tokens against a 131,072-token context: no output budget fits them. They are listed with their token counts in
  `extraction/exceeds_context.json`, reported, and no longer block export (they are retried cheaply on later runs,
  without an LLM call, in case the context window grows).
- **Tokenizer load race.** Extraction workers no longer import `transformers` and load the tokenizer concurrently at
  the start of a run, which failed one attempt per worker.

### Added
- **`extract` stops before the first LLM call if finished extractions would be re-run** because their inputs changed
  (article text, prompt/schema, model or sampling settings), and says how many; `--reextract` proceeds.
- `scripts/rekey_extraction_tasks.py`: one-off upgrade of 0.3.0 fingerprints. Recomputes each succeeded task's old
  fingerprint with the budget values given and, on an exact match only, stores the new one. Dry run by default.
  Checked against the run-3 ledger: all 5,246 succeeded in-scope tasks match (4,931 with 32,768/8,192, 315 with
  60,000/256).

## 0.3.0 — 2026-11-07

A simpler, easier-to-explain evidence selection: one search per pair, then a check that the article really mentions
the variant.

### Changed
- **One PMC search per (target, rsID): `<search_term> AND rsID`.** The rsID-only search is removed (in run 2 it added
  22,023 candidate tasks that never matched the target's terms). Cached pair searches are reused; the old
  `pmc_search_rsid` ledger rows are ignored. `pmc/pairs.parquet` and `pmc/search_summary.parquet` drop the
  `discovered_by` / `rsid_search_*` columns (now `search_total`, `search_returned`, `search_truncated`).
- `evidence.article_source` is retired: `target_query` is accepted and ignored, `any` is a configuration error.
- `evidence.max_articles_per_pair` keeps the newest PMCIDs (the "found by both searches" preference no longer exists).

### Added
- **Task filter: the rsID must appear in the parsed article text** — the exact text the LLM reads — as a whole token
  (case-insensitive, `rs 123` allowed, `rs1234` never matches `rs123`). Computed by `pmc` into
  `pmc/rsid_mentions.parquet` (recomputed only when the parsed text changes) and applied before the caps; excluded
  tasks are counted as `rsid_not_in_article`. Articles that match only through their reference list or supplementary
  files no longer cost an extraction call.
- `gwas-pmc plan` shows candidates → unavailable → no rsID mention → eligible, then the cap grid (rsIDs per target ×
  articles per pair). The report funnel and `export/provenance` carry the mention counts.
- Blog Diagram 1 decisions and the evidence ER model updated to match.

## 0.2.2 — 2026-11-07

From the second three-highs run (286 extraction tasks in 4.6 h): 194 of the 198 failed attempts were
`main_result_quote is not present verbatim in the supplied article`, 40 % of all attempts were retries, and 6 tasks used
all 10 attempts on the quote alone. Diagnosis: [`docs/evidence/quote_check_diagnosis.md`](docs/evidence/quote_check_diagnosis.md).

### Fixed
- **A quote mismatch no longer re-runs the extraction.** The quote is located in the article by `llm/quotes.py`
  (`verbatim` → `normalized`: case, spacing, table separators, ×/x, ^, trailing punctuation → `snapped`: fuzzy span
  that keeps every number, rsID, allele, effect-direction word and negation of the model's quote). The stored
  `main_result_quote` is always article text, or null when the quote cannot be located (`unverified`, `too_long`); the
  model's wording and the outcome are kept in the payload's `quote_check`. rsID/topic mismatches still retry.
- **Parser v2 (`jats-evidence-v2`).** Numeric citation markers are removed ("East Asians<sup>20</sup> and" was
  "East Asians20 and"), and line breaks / paragraphs inside table cells and other blocks become spaces
  ("rs10096633<break/>426,299" was "rs10096633426,299"). Author-year citations and table/figure references are kept.
  Re-parsing uses the cached XML; extraction refuses article text made by an older parser.

### Changed
- Extraction prompt `study_extraction_v3`: one contiguous passage copied character for character, no "...", no added
  labels. With the new parser this re-runs finished extraction tasks once (earlier attempts are archived).
- `review/evidence_review.csv` adds `quote_status` and `model_quote`; `allele_findings.jsonl` adds `quote_status`;
  the report counts quote outcomes.

### Added
- `scripts/diagnose_quotes.py <work_dir>`: re-checks failed quotes of a 0.2.1 run against the cached articles
  (parser v1 and v2), no LLM or network calls.

## 0.2.1 — 2026-11-07

From the first three-highs run (stopped at `pmc` after 1 h 43 min: 3 of 22,068 PMC records returned HTTP 400 from EFetch).

### Fixed
- Permanently unavailable articles (EFetch HTTP 4xx, empty or unparseable article XML) no longer stop the run: they are
  listed in `pmc/unavailable_documents.json` and excluded from extraction. Transient failures still stop the stage, and so
  does unavailability above `ncbi.max_unavailable_document_fraction` (default 1 %), which signals a systemic problem.
- NCBI credentials no longer leak into error messages, the ledger, `failure_summary.json` or `workflow.log` (requests puts
  the full query string, including `api_key` and `email`, in exception text). `scripts/redact_secrets.py` cleans runs made
  with 0.2.0.
- Truncated transfers ("Response ended prematurely", `ChunkedEncodingError`) are retried inside the NCBI client.

### Added
- `evidence` config: `article_source` (`any` | `target_query`), `max_articles_per_pair`, `max_tasks` (refuses oversized
  extraction runs). The selected tasks are written to `extraction/study_pairs.parquet` with exclusion counts in
  `extraction/study_scope.json`; filter and export use the same file.
- `gwas-pmc plan`: extraction task counts (and hours, once throughput is measured) for a grid of scope settings.

## 0.2.0 — 2026-11-06

Prepared for the three-highs run (hyperlipidemia, hypertension, hyperglycemia) after reviewing the 2026-09-16 pilot run. Diagnosis: [`docs/evidence/pre_run_evidence.md`](docs/evidence/pre_run_evidence.md).

### Fixed
- **Token budgeting on transformers 5.x.** `apply_chat_template(tokenize=True)` returns a `BatchEncoding`; `len()` of it is 2, so every prompt was counted as 2 tokens and the context-overflow guard never fired. Token IDs are now counted explicitly (regression test with a real tokenizer).
- **Reasoning budget exhaustion.** GPT-OSS responses with `content=null` / `finish_reason="length"` (131 failed attempts in the pilot) raise `IncompleteCompletionError` with usage and finish reason recorded per attempt. Output truncated at `max_tokens` is never handed to JSON repair.
- **Trait echo failures.** The classifier answers with batch IDs instead of copying trait strings (39 pilot attempts failed on re-typed strings such as non-breaking spaces). Prompt and schema bumped to `trait_classification_v2`.
- **Secrets in config.** `*_env` fields must be environment-variable names; pasted e-mail addresses/API keys are rejected. The pilot configs had both values in these fields, so they were never sent to NCBI and the key was copied into `run_manifest.json`.
- Non-transient HTTP 4xx from SGLang fails fast instead of being retried by the transport loop.
- Verbatim-quote validation normalises only presentation differences (NFKC, dash/quote variants, whitespace).
- A changed task fingerprint (e.g. new prompt version) now archives earlier attempts instead of deleting them, so re-using a pilot work directory keeps its history.
- Editing a target's PMC `search_term` no longer invalidates trait classification (only prompt-visible target fields are fingerprinted).
- A model that echoes `gwas_trait` next to the item ID is tolerated (the ID is authoritative).
- Truncated content from `finish_reason=length` responses is saved for diagnosis.

### Added
- Target traits accept `{name, definition, search_term}`; the expert definition is included in both prompts (`study_extraction_v2`). Plain strings still work.
- Per-stage `extra_request_body` (`llm.classification` / `llm.extraction`).
- Stage 0 v2 keeps `CHR_ID`, `CHR_POS`, Ensembl gene mapping, context and risk-allele columns (counts unchanged).
- Expert review loop: `review/classification_review.csv` → `snp_sets.overrides_csv`; `snp_sets.min_confidence`.
- `annotate` stage: rsID → GRCh38 position/genes → gene body ± flank buckets, variant windows, merged BED regions, scope fractions.
- `snp_sets.max_rsids_per_target_for_evidence`: cap PMC/extraction work per target without shrinking Output 1.
- Export: `allele_findings.jsonl` and `review/evidence_review.csv` with an allele/strand sanity flag.
- `report` stage (`report/metrics.{json,md}`), written even when `run` fails; counts archived attempts, and LLM wall clock is the union of attempt intervals.
- `run` checks that `annotation.gene_gtf` and `snp_sets.overrides_csv` exist before any LLM work.
- `lookup` subcommand mirroring the RAG backend's topic → rsID → genotype match.
- `--retry-failed` with archived attempt history.
- `config/three_high.yaml`, runbook, evidence scripts, blog draft and figures.
- Stage 0 v3 records the distinct-GWAS-study histogram; `annotate` exports the full gene-bucket scheme
  (`gene_bucket_scheme.tsv.gz`), top genes per target and target combinations; `report` adds distributions
  (classification examples with rationale, confidence, overlap, PMC articles per pair, evidence funnel, ancestry,
  study design, suitability, allele check, completion-token quantiles).
- `docs/DATA_SPEC.md`; blog figures rebuilt as engineering diagrams (workflow tracks with owners and decisions,
  gene-bucket mapping, three-layer architecture, GWAS input table, evidence ER model) and data-driven charts;
  `fill_blog_numbers.py` renders `{{table:…}}` placeholders.
- End-to-end integration test with fake SGLang/NCBI clients.

### Changed
- Package version 0.2.0. Classification and extraction tasks from 0.1.0 runs are invalidated by the new prompts (by design); Stage 0 re-runs once because its stage version changed.

## 0.1.0

Initial clean-room workflow: Stage 0 GWAS preprocessing, multi-label trait classification, SNP sets, PMC search/fetch/parse, one-article extraction, deterministic filter, compatibility export.
