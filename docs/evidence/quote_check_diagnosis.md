# Quote check diagnosis — three-highs run 2 (2026-11-07)

Input: the run's `extraction/attempts` and `extraction/raw` artifacts and `workflow.log`. The parsed article texts were
not part of the upload, so each failed quote was compared with the quote that passed for the same task (a known
substring of the article), and the parser's behaviour was reproduced on the JATS constructs involved.
`scripts/diagnose_quotes.py` repeats the check against the full cached articles on the server.

## What happened

| | |
|---|---:|
| extraction tasks started | 286 |
| succeeded | 278 |
| used all 10 attempts (quote failures only, one also a schema error) | 6 |
| attempts | 476 |
| retries (attempts beyond the first) | 190 (40 %) |
| failed attempts | 198 |
| … `main_result_quote is not present verbatim in the supplied article` | 194 |
| … schema validation | 4 |
| first-attempt success | 221 |
| completion tokens spent on failed attempts | 1.61 M (median 8.1 k per attempt) |

So most tasks did succeed in the end, but the quote check decided how often each task had to run, and it was the only
reason six tasks failed.

## Root causes

**1. The article text the model saw (parser v1).** `text_of()` joined the text of all child elements with nothing in
between, so line breaks and paragraphs inside table cells ran together, and numeric citation markers stayed in the
sentence:

| article text (v1) | model's quote |
|---|---|
| `rs1000778T allele: ↓ ARA levels` | `rs1000778 T allele: ↓ ARA levels` |
| `rs10096633426,299TG↓ 9.3 mg/dL<5 × 10−8` (table row) | `rs10096633 326,299 TG↓ 9.3 mg/dL <5 × 10⁻⁸` |
| `rs10116277TT (1)GG-0.514 (0.269–0.983)0.044GT` | `rs10116277 TT (1) GG-0.514 (0.269–0.983) p = 0.044` |
| `… in East Asians 20 and higher serum magnesium in 21 …` | the sentence without the citation numbers |

The model reads such text as separate tokens and writes them back separately. In the second row it also misread the
glued position as 326,299 / 26,299, so the representation damaged the extraction, not only the check. Two of the six
exhausted tasks are on that article (PMC7838176).

**2. An all-or-nothing check on a ~8 k-token call.** The check removed only Unicode, dash and whitespace differences.
A missing final period, a lower-case first letter, `x` for `×`, `10^-8` for `10⁻⁸` or a different space around `=`
threw away an extraction whose other fields were fine. At temperature 1.0 the retry is a new sample of everything, not
a corrected quote.

**3. The model does not always quote.** It sometimes drops a clause, joins fragments with "...", adds a column label
(`P_logit 0.344`) or paraphrases (`Four causal loci (…) confirmed through transcriptomics MR.`).

Of the 79 failed quotes from tasks that later passed with a quote, the 0.2.2 check resolves:

| outcome | quotes | example |
|---|---:|---|
| `normalized` (presentation only) | 19 | `the CS for …` → `The CS for …`; `Apo A1 (rs964184, …)` → `ApoA1 (rs964184, …)` |
| `snapped` (same passage, edited) | 28 | `The rs1011685 variant in LPL was positively associated with HDL-C …` → article: `… was positively and IGF1 rs860598 was negatively associated with HDL-C …` |
| `unverified` (quote dropped, extraction kept) | 32 | paraphrases, other passages, v1 glued rows |

These counts are a lower bound, because the reference text is only the passing quote, not the whole article. The other
115 failed quotes come from tasks that never passed or passed without a quote; `diagnose_quotes.py` covers them.

## Decisions (0.2.2)

- **The quote is provenance, not a reason to re-run.** It is located in the article and stored as article text, or
  set to null. Only rsID/topic mismatches and schema errors still retry.
- **A fuzzy match must not change the meaning.** A snapped span must contain every number, rsID, allele letter and
  effect-direction word of the model's quote, with the same negation. Otherwise the quote is dropped. A swapped
  allele (`T allele` vs `A allele`) scores 0.98 on similarity alone, so this guard is required.
- **Reviewers see both.** `quote_status` and the model's wording (`model_quote`) are in `review/evidence_review.csv`.
- **Fix the text at the source.** Parser v2 separates block content and drops numeric citations. Prompt v3 asks for one
  contiguous passage copied exactly.
- **Cost.** The 278 finished tasks run once more against the new article text, about the run-2 time for those tasks
  or less without quote retries. Retries took 40 % of the attempts, so throughput at the same settings should rise
  to roughly 1.6× (an estimate until the next run is measured). That still leaves the 69,480-task scope far beyond a
  single GPU's budget, so the scope is chosen with `gwas-pmc plan`.
