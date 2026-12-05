import pytest

from gwas_pmc.annotation import GRCH38_CHROM_LENGTHS, merge_intervals, read_gtf_genes, _selection
from gwas_pmc.snp_sets import load_expert_overrides

GENCODE = (
    'chr1\tHAVANA\tgene\t101\t200\t.\t+\t.\tgene_id "ENSG00000000010.7"; gene_type "protein_coding"; gene_name "AAA";\n'
    'chr1\tHAVANA\tgene\t150\t400\t.\t+\t.\tgene_id "ENSG00000000011.2"; gene_type "lncRNA"; gene_name "BBB";\n'
    'chrM\tHAVANA\tgene\t1\t50\t.\t+\t.\tgene_id "ENSG00000000012.1"; gene_type "Mt_tRNA"; gene_name "MT-X";\n'
)


def test_gencode_gtf_chr_prefix_versions_and_biotype_filter(tmp_path):
    path = tmp_path / "g.gtf"
    path.write_text(GENCODE)
    genes = read_gtf_genes(path, chromosomes=["1", "X"])
    assert set(genes) == {"ENSG00000000010", "ENSG00000000011"}
    assert genes["ENSG00000000010"].chrom == "1"
    coding = read_gtf_genes(path, chromosomes=["1"], biotypes=["protein_coding"])
    assert set(coding) == {"ENSG00000000010"}


def test_merge_intervals_and_genome_length():
    assert merge_intervals([(5, 10), (0, 3), (3, 4), (9, 12)]) == [(0, 4), (5, 12)]
    assert sum(GRCH38_CHROM_LENGTHS[c] for c in [str(i) for i in range(1, 23)] + ["X", "Y"]) == 3_088_269_832


def test_every_variant_is_covered(tmp_path):
    path = tmp_path / "g.gtf"
    path.write_text(GENCODE)
    genes = read_gtf_genes(path, chromosomes=["1"])
    facts = {
        "rs1": {"chrom": "1", "pos": 120, "mapping": "within_gene", "gene_ids": ["ENSG00000000010"]},
        "rs2": {"chrom": "1", "pos": 5000, "mapping": "flanking_genes", "gene_ids": ["ENSG00000000011"]},
        "rs3": {"chrom": None, "pos": None, "mapping": "unmapped", "gene_ids": []},
    }
    facts["rs4"] = {"chrom": "MT", "pos": 10, "mapping": "unmapped", "gene_ids": []}
    in_scope = {c: GRCH38_CHROM_LENGTHS[c] for c in ["1", "X"]}
    sel = _selection(facts, facts, genes, 10, in_scope)
    assert sel["covered_by"] == {"rs1": "gene_bucket", "rs2": "variant_window", "rs3": "no_position", "rs4": "chrom_not_in_scope"}
    assert sel["gene_regions"]["1"] == [(90, 210)]
    assert set(sel["gene_buckets"]) == {"ENSG00000000010"}
    assert sel["regions"]["1"] == [(90, 210), (4989, 5010)]
    wide = _selection(facts, facts, genes, 10, GRCH38_CHROM_LENGTHS, "flanking_gene_buckets")
    assert set(wide["gene_buckets"]) == {"ENSG00000000010", "ENSG00000000011"}


def test_expert_overrides_reject_typos(tmp_path):
    targets = [{"target_id": "T0001", "target_trait": "Hypertension"}]
    good = tmp_path / "ok.csv"
    good.write_text("gwas_trait,target,expert_decision\nSystolic blood pressure,hypertension,exclude\nHeight,T0001,\n")
    out = load_expert_overrides(good, targets=targets, known_traits={"Systolic blood pressure", "Height"})
    assert out == {("Systolic blood pressure", "T0001"): {"decision": "exclude", "note": "", "line": 2}}
    bad = tmp_path / "bad.csv"
    bad.write_text("gwas_trait,target,expert_decision\nSystolic blod pressure,T0001,exclude\n")
    with pytest.raises(ValueError, match="not among qualifying"):
        load_expert_overrides(bad, targets=targets, known_traits={"Systolic blood pressure"})
