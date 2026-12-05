# Evidence available before the LLM run

Everything on this page is deterministic and was generated without an LLM. Re-generate with:

```bash
gwas-pmc --config config/three_high.yaml preprocess
python scripts/pre_run_evidence.py runs/three_high/artifacts/gwas
python scripts/pilot_diagnosis.py <pilot work_dir>/state.sqlite
```

## 1. Stage 0: GWAS Catalog → candidate variants

Stage 0 v2 (which now also keeps position, gene and risk-allele columns) reproduces the v0.1 counts exactly on the same archive; it ran in 47 s on one CPU core.

Source: `gwas_catalog_v1.0.2-associations_e115_r2026-02-16_full.tsv` (sha256 `97790a2fbf6b…`)

| Stage 0 step | rows / items |
|---|---:|
| Association rows in the Catalog release | 1,061,816 |
| Excluded: p > 5e-8 | 151,777 |
| Excluded: SNPS not a single valid rsID | 152,273 |
| Excluded: multi-SNP / haplotype / interaction rows | 4,046 |
| Excluded: invalid p-value or missing trait | 5 |
| Genome-wide significant single-rsID rows | 753,715 |
| Excluded: rsID reported by < 4 distinct GWAS studies | 364,121 |
| Qualifying association rows | 389,594 |
| Qualifying rsIDs | 33,206 |
| Unique GWAS trait descriptions (LLM screening input) | 25,926 |

rsID annotation readiness over all 33,206 qualifying rsIDs (from Catalog columns, GRCh38/Ensembl):

| Property | rsIDs | share |
|---|---:|---:|
| GRCh38 position available | 33,139 | 99.8% |
| Position conflicts across rows | 0 | 0.0% |
| Inside ≥1 Ensembl gene (SNP_GENE_IDS) | 23,752 | 71.5% |
| Intergenic, mapped to flanking genes | 9,387 | 28.3% |
| No gene mapping | 67 | 0.2% |
| ≥1 Catalog risk allele (A/C/G/T) | 32,503 | 97.9% |

These shares are why rsID → gene/region bucketing can be done deterministically from the Catalog release itself; only gene *intervals* need an external GTF (Ensembl 115, the release the Catalog was mapped with).

## 2. Pilot run (2026-09-16): what the first LLM screen taught us

The pilot used the same Catalog snapshot with seven wellness targets (energy expenditure, metabolic function, tanning, weight-loss response, skin aging, sleep, caffeine metabolism) on GPT-OSS-120B served by SGLang (`reasoning_effort: high`, classification output cap 10,000 tokens, batch 32, concurrency 4). It is not the three-highs run, but it is the same code path and the same 25,926 trait strings.

| Measure | Value |
|---|---:|
| Trait strings screened | 25,926 |
| Batches | 811 |
| Wall clock | 2 h 41 min |
| Batches valid on first attempt | 710 (87.5%) |
| Batches valid after ≤3 clean retries | 778 (95.9%) |
| Batches still failing | 33 (4.1%) |
| Completion tokens per successful batch (median / p90 / max) | 3,404 / 7,309 / 9,981 |

Failed attempts by cause and the v0.2 fix:

| Failed attempts | Cause | Fix in v0.2 |
|---:|---|---|
| 131 | `content` was null: reasoning consumed the 10k budget (max successful completion 9,981 tokens) | `IncompleteCompletionError` with `finish_reason`/usage recorded; per-stage `reasoning_effort: medium` and 16k cap for classification |
| 20 | item count differed from the batch | model answers by batch ID; exact ID-set check |
| 19 | model re-typed trait strings (e.g. non-breaking space → space, `1-arachidonoyl-gpc` → `1-arachidonoylgpc`) | model never copies trait text; strings are re-attached from the batch plan |
| 12 | schema validation | unchanged (strict schema + clean retry) |

Two further defects were visible only in the ledger:

- every recorded `input_tokens` value was **2**: transformers 5.17 returns a `BatchEncoding` from `apply_chat_template`, and `len()` of it counts keys. Context budgeting and the overflow guard were silently disabled (fixed; regression test uses a real transformers tokenizer);
- the NCBI email and API key had been pasted into `email_env` / `api_key_env`, so neither was sent to NCBI, and the key was copied into `run_manifest.json` (config now rejects anything that is not an env-var name; the key should be rotated).
