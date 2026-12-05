# Runbook: three-highs evidence run (hyperlipidemia · hypertension · hyperglycemia)

This is the step-by-step history of the study, including recovery from earlier versions. To reproduce the final run, use [`REPRODUCE.md`](REPRODUCE.md).

Run on the GPU server that hosts SGLang. Each step is resumable: re-running a command reuses finished work.

## 0. One-time setup

```bash
# Rotate the NCBI API key that was pasted into the old configs, then:
export NCBI_EMAIL='you@example.org'
export NCBI_API_KEY='<new key>'
export HF_HOME=/data/

pip install -e '.[dev]' && pytest                     # 40+ tests, no network needed
wget -P data/reference https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/Homo_sapiens.GRCh38.115.gtf.gz
bash llm_server.sh                                    # SGLang + GPT-OSS-120B, --reasoning-parser gpt-oss
```

Old `runs/` and `runs.zip` contain the leaked key inside `run_manifest.json`; keep them out of git (both are git-ignored) or delete them.

## 1. Output 1 (≈ 3 h of LLM time, based on the pilot)

```bash
C=config/three_high.yaml
gwas-pmc --config $C preprocess          # ~1 min; 33,206 rsIDs, 25,926 traits
gwas-pmc --config $C classify            # 25,926 traits in ~811 batches
gwas-pmc --config $C status              # any failed batches?
gwas-pmc --config $C --retry-failed classify   # only if needed
gwas-pmc --config $C snp-sets
gwas-pmc --config $C report
```

Check `runs/three_high/artifacts/report/metrics.md` (finish reasons, first-attempt success, matches by confidence).

## 2. Expert review of the screen

1. Share `runs/three_high/artifacts/review/classification_review.csv` with the domain experts.
2. They fill `expert_decision` (`include` / `exclude`; blank = accept) and optionally `expert_note`, and may add rows for traits the screen missed.
3. Save it as `review/three_high_expert_decisions.csv`, set `snp_sets.overrides_csv: ../review/three_high_expert_decisions.csv`, then:

```bash
gwas-pmc --config $C snp-sets            # no LLM calls; decisions recorded in snp_sets/selection.json
gwas-pmc --config $C annotate            # BED + scope metrics for the WGS team
gwas-pmc --config $C report
python docs/blog/figures/build_figures.py --annotation runs/three_high/artifacts/annotation
```

Hand `annotation/selected_regions.bed` (and per-target BEDs, `gene_buckets.tsv`) to the WGS/edge workstream.

## 3. Size the evidence run before starting it

```bash
gwas-pmc --config $C pmc                 # '<search_term> AND rsID' searches, fetch/parse, rsID mention check; no LLM
gwas-pmc --config $C plan                # task counts for a grid of scope settings → report/extraction_plan.md
```

`pmc` excludes articles NCBI permanently refuses (HTTP 4xx from EFetch, or no parseable article XML) and lists them in `pmc/unavailable_documents.json`; it still stops on transient failures (re-run with `--retry-failed pmc`) or when more than `ncbi.max_unavailable_document_fraction` of documents are unavailable.

Extraction is one long-context GPT-OSS call per (target, rsID, article) and is memory-bound on one GPU (about two concurrent requests), so scope it deliberately:

1. **Calibrate.** Pick a small scope (e.g. `snp_sets.max_rsids_per_target_for_evidence: 20`, `evidence.max_articles_per_pair: 3`), run `extract`, then `gwas-pmc plan` again: the plan now shows hours per scope from the measured extractions per hour.
2. **Choose the scope** that fits the time budget, set `evidence.max_tasks` just above it, and run `extract`. Finished extractions are reused, so widening the scope only runs the new tasks.

### Recovering the first three-highs run (stopped at `pmc`: 3 failed documents)

```bash
python scripts/redact_secrets.py runs/three_high    # v0.2.0 wrote the NCBI key into error messages
gwas-pmc --config $C pmc                             # searches/fetches are reused; the 3 HTTP-400 records become "unavailable"
gwas-pmc --config $C plan
```

Then continue with the calibration above. Do not use `run` for the evidence stage until the scope is chosen: `evidence.max_tasks` stops `extract` if the scope is larger than intended.

### Continuing after the second run (0.2.1 → 0.3.0)

```bash
pytest                                              # 90+ tests
python scripts/diagnose_quotes.py runs/three_high   # optional: how the new quote check resolves run 2's failures (no LLM)
gwas-pmc --config $C pmc                            # reuses the '<search_term> AND rsID' searches and cached XML (no new
                                                    # downloads), re-parses with parser v2, runs the rsID mention check
gwas-pmc --config $C plan                           # eligible tasks after the mention check, then the cap grid
gwas-pmc --config $C extract                        # calibration scope first (see above)
```

`plan` and `extract` stop with a message until `pmc` has re-parsed the articles and written `pmc/rsid_mentions.parquet`.
Remove `evidence.article_source` from older configs (`target_query` is accepted and ignored; `any` is an error). The 278
extractions finished under 0.2.1 run once more if they are still in scope (new article text and prompt); their attempts
are archived, not deleted.

### Continuing after the third run (0.3.0 → 0.3.1: re-extraction after a budget change)

Changing `minimum_output_tokens` / `output_token_cap` re-ran finished extractions in 0.3.0. After installing 0.3.1:

```bash
python scripts/rekey_extraction_tasks.py --config $C \
    --output-token-cap 32768 60000 --minimum-output-tokens 8192 256     # dry run: expect 5,246 to rekey
python scripts/rekey_extraction_tasks.py --config $C \
    --output-token-cap 32768 60000 --minimum-output-tokens 8192 256 --apply
gwas-pmc --config $C extract     # re-runs only the 5 tasks interrupted mid-rerun; 5 over-long articles are excluded
gwas-pmc --config $C filter && gwas-pmc --config $C export && gwas-pmc --config $C report
```

### Continuing after 0.3.1 (0.4.0: classification vote, quality report)

The finished classification is reused as run 1; runs 2 and 3 add 2 × ~811 batches (~1.5 h). Output 1 may change, so the
later stages run again; finished searches, downloads and extractions are reused, and pairs that leave Output 1 leave
the extraction scope.

```bash
gwas-pmc --config $C classify      # runs 2-3 only; writes classification/votes.parquet and votes_summary.json
gwas-pmc --config $C snp-sets      # Output 1 from labels with >= 2 of 3 votes, then expert decisions
gwas-pmc --config $C annotate
gwas-pmc --config $C pmc           # searches only new (target, rsID) pairs
gwas-pmc --config $C plan          # new tasks, if any
gwas-pmc --config $C extract
gwas-pmc --config $C export        # recomputes the filter
gwas-pmc --config $C report        # report/quality.json + "Quality controls" in metrics.md
```

Remove `snp_sets.min_confidence` from older configs (`low` is accepted and ignored).

## 4. Output 2

```bash
gwas-pmc --config $C extract             # one article per request; tune llm.extraction.concurrency
gwas-pmc --config $C --retry-failed extract    # only if failures were transient
gwas-pmc --config $C filter
gwas-pmc --config $C export
gwas-pmc --config $C report
```

Share `review/evidence_review.csv` with the experts (`allele_check` = `possible_strand_flip` / `no_overlap` deserve a look). Hand `export/T000*_*.json` and `export/allele_findings.jsonl` to the RAG workstream.

## 5. Blog numbers, figures and example

```bash
python scripts/fill_blog_numbers.py runs/three_high/artifacts/report/metrics.json docs/blog/post.md > docs/blog/post.rendered.md
python docs/blog/figures/build_figures.py --work-dir runs/three_high          # stamps counts; real gene-bucket figure
python docs/blog/figures/build_charts.py --work-dir runs/three_high --pilot-ledger <pilot work_dir>/state.sqlite
gwas-pmc --config $C lookup --topic Hyperlipidemia --variants rs3764261-CC     # candidate example records
```

`fill_blog_numbers.py` fills `{{metrics:…}}` numbers and `{{table:…}}` tables; it exits non-zero and leaves `[[TBD: …]]` for anything the run did not produce. Charts without data are written as labelled placeholders. Pick the §1 example from records with `allele_check = consistent` and suitability ≥ `suitable_as_supporting_evidence`, after expert review. PNG copies of the figures are 2x screenshots of the SVGs.
