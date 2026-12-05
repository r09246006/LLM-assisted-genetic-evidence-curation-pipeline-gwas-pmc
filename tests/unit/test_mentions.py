import pytest

from gwas_pmc.pmc.mentions import count_rsid_mentions


@pytest.mark.parametrize("text,n", [
    ("The rs7903146 T allele", 1),
    ("RS7903146 and rs7903146-T", 2),
    ("rs 7903146 (TCF7L2)", 1),
    ("rs7903146|0.21", 1),                 # table cell
    ("rs79031460 and rs790314", 0),        # other rsIDs that share digits
    ("chrs7903146", 0),
    ("", 0),
])
def test_rsid_is_matched_as_a_whole_token(text, n):
    assert count_rsid_mentions(text, "rs7903146") == n
