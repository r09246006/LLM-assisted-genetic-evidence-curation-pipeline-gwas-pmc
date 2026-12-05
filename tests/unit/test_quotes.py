"""main_result_quote resolution. Cases are taken from failed attempts of the 2026-11 three-highs run."""
import re

import pytest

from gwas_pmc.llm.quotes import canonical, verify_quote

ARTICLE = (
    "[ABSTRACT]\nBackground text about lipids. One locus was replicated.\n\n"
    "[BODY]\n## Results\n\n"
    "The CS for the free lanosterol association included 15 variants, including one variant with high CADD-value "
    "(rs10038095, CADD = 16.2).\n\n"
    "The rs1011685 variant in LPL was positively and IGF1 rs860598 was negatively associated with HDL-C "
    "(P < .05) in both groups combined.\n\n"
    "Lead SNP rs123 reached P = 5 × 10⁻⁸ for LDL‑C.\n\n"
    "We also found an association (p=0.0084). the other loci (Chr 8, peak SNP rs10096633) has been associated with "
    "TG in a larger study from 2010 (Kamatani et al., 2010).\n\n"
    "Pooled OR 1·25 (1·10–1·41).\n\n"
    "[TABLE]\nTable 2 Association results\nSNP | Allele | Beta | P\nrs1000778 | T | 0.12 | 3.1E-09\n"
)


def flat(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def assert_article_text(check):
    assert check.quote is not None and check.quote in flat(ARTICLE)


@pytest.mark.parametrize("quote", [
    "The CS for the free lanosterol association included 15 variants",
    "Lead SNP rs123 reached P = 5 × 10−⁸ for LDL-C.",           # dash variants, NFKC superscripts
])
def test_verbatim_quotes_are_kept_as_written(quote):
    check = verify_quote(quote, ARTICLE)
    assert check.status == "verbatim" and check.quote == quote


@pytest.mark.parametrize("quote", [
    "the CS for the free lanosterol association included 15 variants",       # capitalisation
    "The CS for the free lanosterol association included 15 variants, including one variant with high CADD-value",
    "Lead SNP rs123 reached P = 5 x 10^-8 for LDL-C",                         # x for times, caret, no final period
    "Lead SNP rs123 reached P=5×10-8 for LDL-C.",                       # spacing around symbols
    "rs1000778 T 0.12 3.1E-09",                                              # table cells without separators
    "Pooled OR 1.25 (1.10-1.41)",                                            # Lancet decimal point
])
def test_presentation_differences_resolve_to_article_text(quote):
    check = verify_quote(quote, ARTICLE)
    assert check.status in {"verbatim", "normalized"}
    assert_article_text(check)
    assert check.model_quote == quote


def test_normalized_quote_keeps_final_punctuation_and_offset():
    check = verify_quote("lead snp rs123 reached p = 5 x 10^-8 for ldl-c.", ARTICLE)
    assert check.status == "normalized"
    assert check.quote.endswith("LDL‑C.")
    assert ARTICLE[check.article_offset:].startswith("Lead SNP rs123")


def test_dropped_clause_snaps_to_the_full_article_sentence():
    quote = "The rs1011685 variant in LPL was positively associated with HDL-C (P < .05) in both groups combined."
    check = verify_quote(quote, ARTICLE)
    assert check.status == "snapped"
    assert_article_text(check)
    assert "IGF1 rs860598 was negatively" in check.quote   # the reviewer sees what the article says


def test_snapped_span_does_not_cross_into_the_previous_sentence():
    quote = ("One of these loci (Chr 8, peak SNP rs10096633) has been associated with TG in a larger study "
             "from 2010 (Kamatani et al., 2010).")
    check = verify_quote(quote, ARTICLE)
    assert check.status == "snapped"
    assert check.quote.startswith("the other loci")


@pytest.mark.parametrize("quote", [
    ("The rs1011685 variant in LPL was positively and IGF1 rs860598 was negatively associated with HDL-C "
     "(P < .01) in both groups combined."),                                  # changed number
    ("The rs1011686 variant in LPL was positively and IGF1 rs860598 was negatively associated with HDL-C "
     "(P < .05) in both groups combined."),                                  # changed rsID
    "Four causal loci were confirmed through transcriptomics Mendelian randomisation in this cohort.",  # paraphrase
    "peak SNP rs10096633 for TG",                                            # short and not in the article
])
def test_unlocatable_or_altered_quotes_are_dropped_not_retried(quote):
    check = verify_quote(quote, ARTICLE)
    assert check.status == "unverified"
    assert check.quote is None and check.model_quote == quote


def test_too_long_and_missing_quotes():
    assert verify_quote(" ".join(["word"] * 41), ARTICLE).status == "too_long"
    assert verify_quote(None, ARTICLE).status == "none"
    assert verify_quote("   ", ARTICLE).quote is None


def test_canonical_index_maps_back_to_source():
    text = "A – B | c"
    canon, index = canonical(text)
    assert canon == "a-bc"
    assert [text[i] for i in index] == ["A", "–", "B", "c"]


ALLELE_ARTICLE = ("Results. The A allele of rs200 was associated with higher levels in adults. "
                  "Carriers of rs300 showed no difference in blood pressure.")


@pytest.mark.parametrize("quote", [
    "The T allele of rs200 was associated with higher levels in adults",     # allele swapped
    "The A allele of rs200 was associated with lower levels in adults",      # direction flipped
    "Carriers of rs300 showed a difference in blood pressure",              # negation dropped
])
def test_fuzzy_match_never_changes_allele_direction_or_negation(quote):
    check = verify_quote(quote, ALLELE_ARTICLE)
    assert check.status == "unverified" and check.quote is None
