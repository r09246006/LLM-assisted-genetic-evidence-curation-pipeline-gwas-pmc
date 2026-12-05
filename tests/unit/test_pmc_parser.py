from pathlib import Path

from gwas_pmc.pmc.parser import PARSER_V1, PARSER_V2, PARSER_VERSION, parse_pmc_xml


def test_parser_keeps_tables_figures_and_disclosures_but_not_references():
    xml = (Path(__file__).parents[1] / "fixtures" / "article.xml").read_bytes()
    article = parse_pmc_xml(xml, expected_pmcid="PMC123")
    assert article.pmcid == "PMC123"
    assert article.pmid == "456"
    assert article.journal == "Example Journal"
    assert article.year == "2025"
    assert "The A allele of rs123" in article.article_text
    assert "[TABLE]" in article.article_text
    assert "A | 0.2" in article.article_text
    assert "[FIGURE CAPTION]" in article.article_text
    assert "Public Fund" in article.article_text
    assert "No conflicts declared" in article.article_text
    assert "Reference says rs999" not in article.article_text


CITED = b"""<article><front><article-meta><article-id pub-id-type="pmc">PMC9</article-id>
<title-group><article-title>T</article-title></title-group></article-meta></front>
<body><sec><title>Results</title>
<p>Reported in East Asians<sup><xref ref-type="bibr" rid="b20">20</xref></sup> and in Europeans <xref ref-type="bibr" rid="b21">21</xref>.
Earlier work [<xref ref-type="bibr" rid="b1">1</xref>&#x2013;<xref ref-type="bibr" rid="b3">3</xref>] agreed, as did
Smith (<xref ref-type="bibr" rid="b9">Smith et al., 2010</xref>); see Table <xref ref-type="table" rid="t1">1</xref>.
P was 5 &#xd7; 10<sup>&#x2212;8</sup> , unchanged.</p>
<table-wrap id="t1"><label>Table 1</label><caption><p>Results</p></caption><table>
<tr><th>SNP</th><th>Position</th></tr>
<tr><td>rs10096633<break/>T</td><td>426,299</td></tr>
<tr><td><p>rs1</p><p>A</p></td><td>0.2</td></tr></table></table-wrap>
</sec></body></article>"""


def test_parser_v2_drops_numeric_citations_and_separates_blocks():
    assert PARSER_VERSION == PARSER_V2
    text = parse_pmc_xml(CITED).article_text
    assert "Reported in East Asians and in Europeans." in text
    assert "Earlier work agreed" in text
    assert "Smith (Smith et al., 2010)" in text                # author-year citations are content
    assert "see Table 1." in text                              # table/figure references stay
    assert "5 \u00d7 10\u22128 , unchanged" in text             # superscripts and author spacing untouched
    assert "rs10096633 T | 426,299" in text                     # <break/> no longer glues cell lines
    assert "rs1 A | 0.2" in text
    assert parse_pmc_xml(CITED).parser_version == PARSER_V2


def test_parser_v1_is_still_available_for_comparison():
    old = parse_pmc_xml(CITED, version=PARSER_V1)
    assert old.parser_version == PARSER_V1
    assert "East Asians20 and" in old.article_text
    assert "rs10096633T | 426,299" in old.article_text
