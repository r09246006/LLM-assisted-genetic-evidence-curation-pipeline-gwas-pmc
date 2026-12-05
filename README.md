# GWAS → PMC evidence curation

A resumable, LLM-assisted workflow that turns the GWAS Catalog and PubMed Central into two reusable outputs for an evidence-grounded personal-genomics application:

- **Output 1 — target-associated variant sets.** GWAS associations are filtered deterministically, an LLM screens GWAS trait descriptions against expert-defined target traits, experts confirm or override the screen, and each target gets an rsID set. The `annotate` stage maps those rsIDs to GRCh38 positions, genes and gene-based buckets (BED) for selective WGS preprocessing and edge-device engineering.
- **Output 2 — structured study evidence.** For every target × rsID pair the workflow searches PMC, parses full text, extracts allele-level findings with one article per LLM request, validates every answer, applies a deterministic evidence filter, and exports per-target JSON (topic → rsID → study) plus allele-level findings for genotype-matched RAG retrieval.

LLMs (GPT-OSS-120B served by SGLang) are used only for trait screening and study extraction. Filtering, validation, provenance and orchestration are conventional code, and experts make the selection decisions through review sheets.

**Start here:** [`docs/REPRODUCE.md`](docs/REPRODUCE.md) — how to reproduce the three-highs run and which scripts produce the analysis results.

Background and results: [`docs/blog/post.md`](docs/blog/post.md) · data specification: [`docs/DATA_SPEC.md`](docs/DATA_SPEC.md) · step-by-step history of the three-highs study: [`docs/RUNBOOK_three_high.md`](docs/RUNBOOK_three_high.md) · changes: [`CHANGELOG.md`](CHANGELOG.md).

## Approved semantics implemented

- Genome-wide significance uses `P-VALUE <= gwas.p_value_max` (default `5e-8`).
- `gwas.min_distinct_studies_per_rsid` is a preprocessing parameter resolved **before filtering** and defaults to `4`.
- A distinct GWAS study is a unique non-empty `STUDY ACCESSION` (GCST accession).
- Only rows whose `SNPS` value is one syntactically valid rsID are individually attributable. Multi-SNP/haplotype/interaction rows are excluded; they are never exploded.
- When `MERGED == 1`, a valid `SNP_ID_CURRENT` is used as the canonical rsID and the original rsID remains in provenance.
- The ≥N GWAS-study threshold is global, before target-trait classification.
- GWAS trait classification is multi-label and schema validated. The model refers to traits by batch ID (`G001`…); exact trait strings are re-attached deterministically from the batch plan.
- Majority vote: each trait is classified in three independent runs (run 1 alphabetical, runs 2–3 in reproducible shuffled orders, so every trait gets a different batch and neighbours) and a (trait, target) label enters Output 1 only with at least two of three votes. Discarded labels are kept in `classification/votes.parquet` for analysis only.
- Target traits may carry a short expert-written `definition` (screening intent, not a rule list) and a PMC `search_term`. Both prompts include the definition.
- Expert decisions (`include`/`exclude` per GWAS trait × target) override the vote when Output 1 is built.
- PMC search is one `<search_term> AND rsID` query per (target, rsID) (search term defaults to the target name), keeping the first `search_result_limit` hits (default `30`). Each search records `total_count`, `returned_count`, `limit`, and `truncated`.
- Task filter: a (target, rsID, article) task is extracted only if the parsed article text — exactly what the LLM reads — mentions the rsID as a whole token (`pmc/rsid_mentions.parquet`). This drops articles that match only through their reference list or supplementary files.
- Raw PMC XML is cached once per PMCID. Parsed article text includes abstract/body paragraphs, tables, figure captions, acknowledgements, funding/disclosure material, while excluding reference lists.
- One article is sent per extraction request.
- Extraction output budget is computed from the exact chat-template token count, configured context window, and safety margin. A document that cannot leave the configured minimum output budget fails explicitly with `ContextOverflowError`; it is never silently truncated.
- A response with no usable final content (e.g. reasoning exhausted `max_tokens`, `finish_reason="length"`) is a failed model attempt; truncated output is never passed to JSON repair.
- Both LLM stages use strict Pydantic schemas and semantic validators. `json_repair` is only a syntax fallback.
- Invalid LLM output causes a model retry from a newly rendered copy of the original clean prompt. Prior invalid output or validator feedback is never appended to the conversation.
- The deterministic study filter is exactly:

```python
status == "relevant" \
and variant_type == "substitution" \
and len(allele_details) > 0
```

- Final compatibility export is blocked by failed/incomplete extraction tasks unless `export.allow_partial: true` is explicitly configured.

## Repository layout

```text
config/three_high.yaml           # the hyperlipidemia / hypertension / hyperglycemia study
config/example.yaml              # minimal example
src/gwas_pmc/
  config.py                      # validated configuration
  workflow.py                    # explicit stage coordinator
  gwas/preprocess.py             # streaming GWAS preprocessing (Stage 0)
  classification/runner.py       # batched multi-label LLM trait screen
  snp_sets.py                    # trait → rsID sets, expert overrides, review sheet
  annotation.py                  # rsID → position/genes → gene buckets, BED, scope metrics
  pmc/client.py                  # NCBI E-utilities, retry/backoff/rate limit
  pmc/parser.py                  # evidence-preserving JATS parsing
  pmc/runner.py                  # '<search_term> AND rsID' searches, fetch/cache, parse
  pmc/mentions.py                # task filter input: does the parsed article mention the rsID?
  extraction/scope.py            # deterministic extraction scope (mention filter, caps) and `plan`
  llm/client.py                  # OpenAI-compatible SGLang client + token budget
  llm/parsing.py                 # JSON repair + schema/semantic validation
  llm/quotes.py                  # locate main_result_quote in the article text (or drop it)
  schemas/                       # authoritative Pydantic schemas
  prompts/                       # versioned prompt templates
  extraction/runner.py           # one-article extraction tasks
  extraction/filtering.py        # deterministic filter only
  export.py                      # compatibility JSON, allele findings, evidence review sheet
  report.py                      # run metrics (JSON + Markdown)
  lookup.py                      # reference genotype lookup (RAG retrieval contract)
  state/ledger.py                # SQLite task state and attempt history
  provenance.py                  # reproducibility/run manifest
scripts/                         # pre-run evidence, pilot diagnosis, blog number/table filling
docs/                            # workflow spec, data spec, runbook, evidence pages
docs/blog/                       # blog draft; figures/build_figures.py (diagrams), build_charts.py (result charts)
tests/                           # unit tests + end-to-end test with fake SGLang/NCBI
```

## Installation

Python 3.11+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

SGLang is a separately managed inference service; this repository does not start/stop it. Point `llm.base_url` at its OpenAI-compatible `/v1` endpoint and configure the model/tokenizer/context in YAML (see `llm_server.sh`). For GPT-OSS, launch SGLang with `--reasoning-parser gpt-oss` so reasoning is separated from `message.content`; the client parses only final content. If the tokenizer is stored locally, set `llm.tokenizer` to that path. Request controls such as `reasoning_effort` go in `llm.extra_request_body` (all stages) or `llm.classification.extra_request_body` / `llm.extraction.extra_request_body` (per stage).

Secrets never go in YAML. `*_env` fields hold the **name** of an environment variable and are validated as such:

```bash
export NCBI_EMAIL='you@example.org'
export NCBI_API_KEY='...optional...'
```

With `rate_limit_per_second: auto`, the client uses 8 requests/s with an API key and 2.5 requests/s without.

For the `annotate` stage, download the Ensembl GTF matching the Catalog release (the 2026-02-16 release is mapped with Ensembl 115) and set `annotation.gene_gtf`:

```bash
wget -P data/reference https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/Homo_sapiens.GRCh38.115.gtf.gz
```

Without a GTF the stage still writes positions and gene IDs, and covers each variant with a `pos ± flank` window. rsIDs the Catalog gives no position for (67 of 33,206 candidates in the 2026-02-16 release, mostly indels) are listed in `annotation/uncovered_rsids.tsv`.

## Configure

Copy `config/three_high.yaml` (or `config/example.yaml`) and edit at least `input.target_traits`, the input archive path, the SGLang endpoint/model/tokenizer, and run/cache paths.

```yaml
input:
  target_traits:
    - name: Hypertension
      definition: Blood pressure level (systolic or diastolic) and diagnosed hypertension.
      search_term: hypertension OR blood pressure
    - Hyperlipidemia            # plain strings still work

llm:
  classification: {batch_size: 32, output_token_cap: 16384, extra_request_body: {reasoning_effort: medium}}
  extraction:     {concurrency: 8, output_token_cap: 32768, minimum_output_tokens: 8192}

snp_sets:
  overrides_csv: null                      # expert decisions (see below)
  max_rsids_per_target_for_evidence: null  # optional cap for PMC/extraction only

evidence:                                  # what goes to LLM extraction; size it with `gwas-pmc plan`
  max_articles_per_pair: 5                 # newest PMCID first
  max_tasks: 2000                          # extract refuses to start above this

annotation:
  gene_gtf: ../data/reference/Homo_sapiens.GRCh38.115.gtf.gz
  flank_bp: 10000
  intergenic_policy: variant_window        # or flanking_gene_buckets
```

`state.work_dir` represents a resumable run. Restarting the same command against the same work directory reclaims interrupted `running` tasks and reuses successful tasks whose dependency fingerprints still match. A per-run file lock prevents two coordinators from sharing a work directory on platforms that support `fcntl`. `state.cache_dir` is separate so PMC documents can be shared across runs.

## Run

```bash
gwas-pmc --config config/three_high.yaml run          # all stages, then report
```

or stage by stage:

```bash
gwas-pmc --config config/three_high.yaml preprocess
gwas-pmc --config config/three_high.yaml classify
gwas-pmc --config config/three_high.yaml snp-sets     # writes review/classification_review.csv
gwas-pmc --config config/three_high.yaml annotate     # writes annotation/*.bed, summary.json
gwas-pmc --config config/three_high.yaml pmc          # unavailable articles → pmc/unavailable_documents.json
gwas-pmc --config config/three_high.yaml plan         # extraction task counts / hours per scope setting
gwas-pmc --config config/three_high.yaml extract
gwas-pmc --config config/three_high.yaml filter
gwas-pmc --config config/three_high.yaml export       # writes review/evidence_review.csv
gwas-pmc --config config/three_high.yaml report       # writes report/metrics.{json,md}
gwas-pmc --config config/three_high.yaml status
```

Terminally failed tasks are not retried automatically (the inputs have not changed). After fixing the cause, run the stage again with `--retry-failed`: failed tasks get a fresh attempt budget and their earlier attempts are archived in `archived_attempts`, with raw responses renamed `*.archived-<timestamp>`.

```bash
gwas-pmc --config config/three_high.yaml --retry-failed classify
```

### Expert review loop

1. `snp-sets` writes `artifacts/review/classification_review.csv`: one row per LLM-screened (target, GWAS trait) match with confidence, rationale and how many rsIDs/GWAS studies it brings in.
2. Experts fill `expert_decision` with `include` or `exclude` (blank = accept the screen) and may add rows for traits the screen missed.
3. Set `snp_sets.overrides_csv` to the edited file and re-run `snp-sets` (and downstream stages). The LLM is not called again; decisions and the file hash are recorded in `snp_sets/selection.json`.

`export` writes `artifacts/review/evidence_review.csv` for the same purpose on Output 2 (one row per extraction decision, with an `allele_check` flag comparing extracted alleles with the Catalog's risk alleles, and a `quote_status` saying how the quote was located in the article: `verbatim`, `normalized`, `snapped` (stored quote replaced by the matching article text; the model's wording is in `model_quote`), `unverified` (quote dropped), `too_long` or `none`).

### Reference genotype lookup

```bash
gwas-pmc --config config/three_high.yaml lookup --topic Hyperlipidemia --variants rs3764261-CC rs7412-CT
```

Returns allele-level findings whose allele is one of the user's alleles, mirroring the RAG backend's topic → rsID → genotype matching. Alleles are compared as reported by the article; strand is not harmonised.

## Checkpoints and idempotence

The SQLite ledger stores task state (`pending`, `running`, `succeeded`, `failed`), dependency fingerprints, attempt counts, output paths/hashes, and attempt-level error/validation metadata (including `finish_reason` and token usage for LLM attempts).

Stable task identities include:

```text
trait_classification:<batch-hash>
pmc_search_pair:<target-id>:<rsid>
pmc_fetch:<pmcid>
pmc_parse:<pmcid>
study_extraction:<target-id>:<rsid>:<pmcid>
```

Changing a prompt, schema, target definition, model configuration, source article hash, or relevant configuration invalidates the dependent task without discarding unrelated successful work. Request-budget settings (`context_window`, `output_token_cap`, `minimum_output_tokens`, `context_safety_margin`) are not part of an extraction task's identity, so changing them never re-runs finished extractions. If anything else would re-run finished extractions, `extract` stops before the first LLM call and names the count; pass `--reextract` to proceed. An article longer than the model context is excluded and listed in `extraction/exceeds_context.json`; it does not block export. Parser-version changes reparse cached XML without downloading it again. Filter, annotation, export and report are deterministic derived stages and never call the LLM.

## Artifacts

```text
<work_dir>/
  state.sqlite  run_manifest.json  failure_summary.json  workflow.log
  artifacts/
    gwas/        associations.parquet  rsid_summary.parquet  traits.parquet  exclusions.parquet  stats.json
    classification/  batch_plan.json  batches/*.json  attempts/*  votes.parquet  votes_summary.json  results.parquet
    snp_sets/    snp_sets.parquet  targets.json  T0001.json …  selection.json
    annotation/  variant_annotation.{parquet,tsv}  gene_buckets.tsv  per_chromosome.tsv  uncovered_rsids.tsv
                 selected_regions.bed  selected_regions.T0001.bed …  target_risk_alleles.parquet  summary.json
    pmc/         search/…  search_summary.parquet  pairs.parquet  rsid_mentions.parquet  evidence_scope.json  unavailable_documents.json
    extraction/  study_pairs.parquet  study_scope.json  attempts/…  raw/…
    filter/      decisions.parquet
    review/      classification_review.csv  evidence_review.csv
    export/      T0001_<trait>.json  provenance/T0001.json  allele_findings.jsonl
    report/      metrics.json  metrics.md  extraction_plan.{json,md}
```

`exclusions.parquet` includes row-level reasons for early exclusions and for variants failing the global distinct-study threshold.

## Final output (Output 2)

Each target trait gets one JSON file whose outer shape is compatible with `data/reference/extraction_example.json`:

```json
{
  "rs123": {
    "Study title": {
      "Review": {"...": "..."},
      "Journal": "...",
      "Year": "2025",
      "URL": "https://pmc.ncbi.nlm.nih.gov/articles/PMC123/"
    }
  },
  "rs456": {}
}
```

PMCID is the internal publication identity. Titles are compatibility keys; duplicate titles under one SNP are disambiguated with `[PMCID]`. SNPs with no retained study remain present as `{}`; provenance lists rsIDs that were not searched because of `max_rsids_per_target_for_evidence`. `allele_findings.jsonl` flattens retained records to one line per (topic, rsID, allele) for genotype matching.

The compatibility JSON intentionally excludes run metadata. Reproducibility information lives in `run_manifest.json`, per-target provenance, search summaries, source hashes and the SQLite ledger.

## Tests

```bash
pytest
```

Unit tests cover the approved inclusion semantics, exact filtering rule, clean-prompt retries, ID-based classification, token counting with a real transformers tokenizer, incomplete-completion handling, context budgeting, NCBI truncation/retry behavior, cache/task invalidation, JATS evidence preservation, annotation buckets, and expert overrides. `tests/integration/test_end_to_end.py` runs every stage on a synthetic Catalog with fake SGLang/NCBI clients and checks Output 1, annotation, Output 2, the review sheets, lookup and the report.

On the supplied 2026-02-16 GWAS Catalog archive, Stage 0 reads 1,061,816 association rows and yields 33,206 canonical rsIDs meeting the global ≥4 GCST-study rule, with 25,926 unique qualifying GWAS trait descriptions ([`docs/evidence/pre_run_evidence.md`](docs/evidence/pre_run_evidence.md)).
