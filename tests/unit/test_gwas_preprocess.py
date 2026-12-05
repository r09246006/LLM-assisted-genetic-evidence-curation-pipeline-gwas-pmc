from gwas_pmc.config import GwasConfig
from gwas_pmc.gwas.preprocess import normalize_row


def base_row(**overrides):
    row = {
        "P-VALUE": "5e-8",
        "SNPS": "rs123",
        "DISEASE/TRAIT": "Glucose",
        "STUDY ACCESSION": "GCST000001",
        "MERGED": "0",
        "SNP_ID_CURRENT": "",
    }
    row.update(overrides)
    return row


def test_pvalue_boundary_is_inclusive():
    item, reason = normalize_row(base_row(), 2, GwasConfig())
    assert reason is None
    assert item is not None and item.p_value == 5e-8


def test_study_threshold_is_configuration_not_row_logic():
    cfg = GwasConfig(min_distinct_studies_per_rsid=7)
    item, reason = normalize_row(base_row(), 2, cfg)
    assert item is not None and reason is None
    assert cfg.min_distinct_studies_per_rsid == 7


def test_multi_variant_row_is_not_exploded():
    item, reason = normalize_row(base_row(SNPS="rs123 x rs456"), 2, GwasConfig())
    assert item is None
    assert reason == "multi_variant_association"


def test_merged_rsid_is_canonicalized_before_counting():
    item, reason = normalize_row(
        base_row(SNPS="rs123", MERGED="1", SNP_ID_CURRENT="789"), 2, GwasConfig()
    )
    assert reason is None
    assert item.original_rsid == "rs123"
    assert item.rsid == "rs789"


def test_nonfinite_pvalue_is_invalid():
    item, reason = normalize_row(base_row(**{"P-VALUE": "nan"}), 2, GwasConfig())
    assert item is None
    assert reason == "invalid_p_value"
