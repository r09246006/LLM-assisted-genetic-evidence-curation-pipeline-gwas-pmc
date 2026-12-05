# Reproducing the three-highs run

The reference run is `runs/three_high` (work directory) with `cache/` (PMC articles), produced with
`config/three_high.yaml` and this repository at version 0.4.1. Paths below are relative to the repository root.

## What you need

| Input | Where | Notes |
|---|---|---|
| GWAS Catalog associations v1.0.2, e115 r2026-02-16 | `data/gwas_catalog.tar.xz` | 1,061,816 rows |
| Ensembl 115 GTF (GRCh38) | `data/reference/Homo_sapiens.GRCh38.115.gtf.gz` | `wget -P data/reference https://ftp.ensembl.org/pub/release-115/gtf/homo_sapiens/Homo_sapiens.GRCh38.115.gtf.gz` |
| GPT-OSS-120B on SGLang | `bash llm_server.sh` (one 80 GB GPU) | only for `classify` and `extract`; the Hugging Face revision used is in `runs/three_high/run_manifest.json` → `tokenizer.commit_hash` |
| NCBI E-utilities | `export NCBI_EMAIL=… NCBI_API_KEY=…` | only for `pmc`; the key raises the rate limit from 2.5 to 8 requests/s |
| Python ≥ 3.11 | `pip install -e '.[dev]' && pytest` | tests need no GPU or network |

## A. Re-derive the outputs from the reference run (exact, no GPU)

Every stage reuses finished work recorded in `runs/three_high/state.sqlite`, so the deterministic stages rebuild the
same outputs from the stored model answers and PMC articles:

```bash
C=config/three_high.yaml
gwas-pmc --config $C snp-sets     # Output 1 from the stored classification vote (+ expert decisions, if configured)
gwas-pmc --config $C annotate     # gene buckets, BED files
gwas-pmc --config $C pmc          # reuses every stored search and article; no NCBI request
gwas-pmc --config $C export       # recomputes the filter, writes Output 2 and the review sheets
gwas-pmc --config $C report       # report/metrics.md, metrics.json, quality.json
```

`classify` and `extract` also reuse every stored answer, but they connect to the SGLang server first, so they need it
running. `gwas-pmc --config $C run` runs all stages in order.

## B. Run the workflow from scratch (same process, new samples)

Point `state.work_dir` (and optionally `state.cache_dir`) in a copy of the config to empty directories, then:

```bash
gwas-pmc --config <your config> run       # preprocess → classify → snp-sets → annotate → pmc → extract → filter → export → report
```

Expect about 1.6 h for classification (3 runs × 811 batches) and 30–60 h for the ~4,000 extraction tasks on one GPU.
Numbers will differ from the reference run: the model samples at temperature 1.0, and PMC returns whatever is indexed
on the day of the search. The acceptance rules, checks and scope are the same. For a strict re-run, pin
`llm.model_revision` / `llm.tokenizer_revision` to the recorded commit.

Expert review (optional, between `snp-sets` and `pmc`): experts fill `expert_decision` in
`artifacts/review/classification_review.csv`; set `snp_sets.overrides_csv` to the edited file and re-run from
`snp-sets`. The reference run has no expert decisions yet.

## Where the results are

All under `runs/three_high/artifacts/`:

| File | Content |
|---|---|
| `snp_sets/snp_sets.parquet`, `snp_sets/T000x.json` | Output 1: rsIDs per target |
| `annotation/selected_regions*.bed`, `gene_buckets.tsv` | WGS gene buckets for the edge-device team |
| `export/T000x_<trait>.json`, `export/allele_findings.jsonl` | Output 2: study evidence per target; allele-level findings for the RAG app |
| `export/provenance/T000x.json` | why each record was accepted: votes, source hashes, model answer, check results |
| `review/classification_review.csv`, `review/evidence_review.csv` | sheets for expert review |
| `classification/votes.parquet` | every label any classification run proposed, kept or discarded (analysis only) |
| `report/metrics.md`, `report/quality.json` | run report and quality-control statistics |

`docs/DATA_SPEC.md` lists every field, every quality check and the lineage from an exported record back to its sources.

## Analysis scripts

| Purpose | Command | Output |
|---|---|---|
| Run report and quality controls | `gwas-pmc --config $C report` | `report/metrics.{md,json}`, `report/quality.json` |
| Extraction task counts for other scope settings | `gwas-pmc --config $C plan` | `report/extraction_plan.{md,json}` |
| Genotype lookup, same matching rule as the RAG app | `gwas-pmc --config $C lookup --topic Hyperlipidemia --variants rs3764261-CC` | JSON on stdout |
| Stage 0 funnel and position/gene coverage | `python scripts/pre_run_evidence.py runs/three_high/artifacts/gwas` | Markdown (`docs/evidence/pre_run_evidence.md`) |
| Why keyword screening of GWAS traits is unreliable | `python scripts/trait_landscape.py runs/three_high/artifacts/gwas` | Markdown (`docs/evidence/trait_landscape.md`) |
| Blog numbers and tables | `python scripts/fill_blog_numbers.py runs/three_high/artifacts/report/metrics.json docs/blog/post.md > docs/blog/post.rendered.md` | rendered post |
| Blog diagrams | `python docs/blog/figures/build_figures.py --work-dir runs/three_high` | `docs/blog/figures/*.svg` |
| Blog charts | `python docs/blog/figures/build_charts.py --work-dir runs/three_high --pilot-ledger <pilot work_dir>/state.sqlite` | `docs/blog/figures/chart*.svg` |

Maintenance scripts, not needed to reproduce the run: `scripts/prune_run.py` (move files the current outputs do not
use out of a run, see below), `scripts/pilot_diagnosis.py` (attempt outcomes of the 2026-09 pilot ledger), and three
one-off upgrade helpers kept for the record of earlier runs: `diagnose_quotes.py` (0.2.1 quote failures),
`rekey_extraction_tasks.py` (0.3.0 → 0.3.1 fingerprints), `redact_secrets.py` (credentials in 0.2.0 logs).

## Keeping a run directory clean

A work directory accumulates history: tasks from earlier scopes, attempts archived after an input change, parsed
articles from older parser versions. The report counts only the tasks behind the current outputs. To move everything
else out of the run (nothing is deleted; the ledger keeps the full history):

```bash
python scripts/prune_run.py --config $C            # dry run: counts per reason
python scripts/prune_run.py --config $C --apply    # → runs/three_high.superseded/, cache.superseded/ (+ moved_files.tsv)
gwas-pmc --config $C plan && gwas-pmc --config $C report
```
