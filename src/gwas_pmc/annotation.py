"""Output 1 annotation: target rsIDs -> genomic position, genes, and gene-based WGS buckets.

Deterministic (no LLM). Positions and rsID-to-gene mapping come from the GWAS Catalog release itself
(GRCh38, Ensembl-mapped). Gene intervals come from an Ensembl/GENCODE GTF on the same assembly.

Bucket model (agreed with the WGS workstream):
  * gene bucket  = gene body +/- ``annotation.flank_bp``;
  * every target rsID with a GRCh38 position must fall inside a selected bucket. A variant whose mapped
    genes' buckets do not contain it (e.g. intergenic, far from the flanking genes) gets a variant window
    ``pos +/- flank_bp``. rsIDs without a Catalog position are listed in ``uncovered_rsids.tsv``;
  * overlapping selected buckets are merged into regions (BED) for selective WGS preprocessing.

The reported fractions describe *selection scope* (how much of the gene-bucketed genome the PoC needs).
They are not measurements of compute or storage savings.
"""
from __future__ import annotations

import bisect
import csv
import gzip
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from gwas_pmc.config import WorkflowConfig
from gwas_pmc.parquet_io import iter_parquet_rows, write_parquet_rows
from gwas_pmc.prompt_templates import target_map
from gwas_pmc.state import ArtifactStore
from gwas_pmc.util import atomic_write_text, sha256_file

ANNOTATION_VERSION = "output1-annotation-v1"

# GRCh38 primary-assembly chromosome lengths (UCSC hg38 / GRC). Sum of 1-22,X,Y = 3,088,269,832 bp.
GRCH38_CHROM_LENGTHS: dict[str, int] = {
    "1": 248_956_422, "2": 242_193_529, "3": 198_295_559, "4": 190_214_555, "5": 181_538_259,
    "6": 170_805_979, "7": 159_345_973, "8": 145_138_636, "9": 138_394_717, "10": 133_797_422,
    "11": 135_086_622, "12": 133_275_309, "13": 114_364_328, "14": 107_043_718, "15": 101_991_189,
    "16": 90_338_345, "17": 83_257_441, "18": 80_373_285, "19": 58_617_616, "20": 64_444_167,
    "21": 46_709_983, "22": 50_818_468, "X": 156_040_895, "Y": 57_227_415, "MT": 16_569,
}

ENSG_RE = re.compile(r"ENSG\d{11}")
ATTR_RE = re.compile(r'(\w+) "([^"]*)"')


@dataclass(frozen=True)
class Gene:
    gene_id: str
    gene_name: str
    biotype: str
    chrom: str
    start: int  # 1-based inclusive (GTF)
    end: int    # 1-based inclusive (GTF)


def normalize_chrom(value: str) -> str:
    value = (value or "").strip()
    if value.lower().startswith("chr"):
        value = value[3:]
    if value.upper() in {"M", "MT"}:
        return "MT"
    if value == "23":
        return "X"
    if value == "24":
        return "Y"
    return value.upper() if value.upper() in {"X", "Y"} else value


def _open_text(path: Path):
    raw = path.open("rb")
    head = raw.read(2)
    raw.seek(0)
    if head == b"\x1f\x8b":
        return io.TextIOWrapper(gzip.GzipFile(fileobj=raw), encoding="utf-8")
    return io.TextIOWrapper(raw, encoding="utf-8")


def read_gtf_genes(path: str | Path, *, chromosomes: Iterable[str], biotypes: Iterable[str] | None = None) -> dict[str, Gene]:
    """Stream ``gene`` records from an Ensembl or GENCODE GTF (plain or gzip)."""
    keep_chroms = {normalize_chrom(c) for c in chromosomes}
    keep_biotypes = set(biotypes) if biotypes else None
    genes: dict[str, Gene] = {}
    with _open_text(Path(path)) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 9 or fields[2] != "gene":
                continue
            chrom = normalize_chrom(fields[0])
            if chrom not in keep_chroms:
                continue
            attrs = dict(ATTR_RE.findall(fields[8]))
            raw_id = attrs.get("gene_id") or ""
            if raw_id.endswith("_PAR_Y"):
                continue  # GENCODE duplicates PAR genes on chrY; keep the chrX record under the plain ID
            gene_id = raw_id.split(".")[0]
            if not gene_id:
                continue
            biotype = attrs.get("gene_biotype") or attrs.get("gene_type") or ""
            if keep_biotypes is not None and biotype not in keep_biotypes:
                continue
            genes[gene_id] = Gene(
                gene_id=gene_id,
                gene_name=attrs.get("gene_name") or gene_id,
                biotype=biotype,
                chrom=chrom,
                start=int(fields[3]),
                end=int(fields[4]),
            )
    return genes


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge 0-based half-open intervals that overlap or touch."""
    out: list[tuple[int, int]] = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            if end > out[-1][1]:
                out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def total_bp(merged: Iterable[tuple[int, int]]) -> int:
    return sum(e - s for s, e in merged)


def _contains(merged: list[tuple[int, int]], pos0: int) -> bool:
    i = bisect.bisect_right(merged, (pos0, float("inf"))) - 1
    return i >= 0 and merged[i][0] <= pos0 < merged[i][1]


def _int_or_none(value: str | None) -> int | None:
    try:
        return int(float(str(value).strip())) if value not in (None, "") else None
    except ValueError:
        return None


def _risk_alleles(values: Iterable[str]) -> list[str]:
    alleles = set()
    for v in values:
        for token in re.split(r"[;,]", v or ""):
            if "-" in token:
                allele = token.rsplit("-", 1)[1].strip().upper()
                if re.fullmatch(r"[ACGT]+", allele):
                    alleles.add(allele)
    return sorted(alleles)


def _most_common(counter: Counter):
    if not counter:
        return None
    return sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]


def collect_variant_facts(associations_path: str | Path, rsids: set[str]) -> dict[str, dict]:
    """Aggregate per-rsID position, Ensembl gene mapping and risk alleles over qualifying Catalog rows."""
    columns = [
        "rsid", "chr_id", "chr_pos", "snp_gene_ids", "upstream_gene_id", "downstream_gene_id",
        "upstream_gene_distance", "downstream_gene_distance", "mapped_gene", "context", "strongest_snp_risk_allele",
        "disease_trait",
    ]
    acc: dict[str, dict] = {}
    for row in iter_parquet_rows(associations_path, columns=columns):
        rsid = row["rsid"]
        if rsid not in rsids:
            continue
        a = acc.setdefault(rsid, {
            "positions": Counter(), "within": Counter(), "flank": Counter(), "mapped_gene": Counter(),
            "context": Counter(), "risk": [], "risk_by_trait": defaultdict(list), "rows": 0,
        })
        a["rows"] += 1
        chrom = normalize_chrom(row.get("chr_id") or "")
        pos = _int_or_none(row.get("chr_pos"))
        if chrom and pos:
            a["positions"][(chrom, pos)] += 1
        within = tuple(sorted(set(ENSG_RE.findall(row.get("snp_gene_ids") or ""))))
        if within:
            a["within"][within] += 1
        up = (ENSG_RE.findall(row.get("upstream_gene_id") or "") or [None])[0]
        down = (ENSG_RE.findall(row.get("downstream_gene_id") or "") or [None])[0]
        if up or down:
            a["flank"][(up, _int_or_none(row.get("upstream_gene_distance")), down, _int_or_none(row.get("downstream_gene_distance")))] += 1
        if row.get("mapped_gene"):
            a["mapped_gene"][row["mapped_gene"].strip()] += 1
        if row.get("context"):
            a["context"][row["context"].strip()] += 1
        if row.get("strongest_snp_risk_allele"):
            a["risk"].append(row["strongest_snp_risk_allele"])
            a["risk_by_trait"][row.get("disease_trait") or ""].append(row["strongest_snp_risk_allele"])

    facts: dict[str, dict] = {}
    for rsid in rsids:
        a = acc.get(rsid)
        if a is None:
            facts[rsid] = {"chrom": None, "pos": None, "position_conflict": False, "mapping": "unmapped",
                           "gene_ids": [], "flank": None, "mapped_gene": "", "context": "", "risk_alleles": [],
                           "risk_alleles_by_trait": {}, "raw_risk": []}
            continue
        position = _most_common(a["positions"])
        within = _most_common(a["within"])
        flank = _most_common(a["flank"])
        if within:
            mapping, gene_ids = "within_gene", list(within)
        elif flank:
            mapping, gene_ids = "flanking_genes", [g for g in (flank[0], flank[2]) if g]
        else:
            mapping, gene_ids = "unmapped", []
        facts[rsid] = {
            "chrom": position[0] if position else None,
            "pos": position[1] if position else None,
            "position_conflict": len(a["positions"]) > 1,
            "mapping": mapping,
            "gene_ids": gene_ids,
            "flank": flank,
            "mapped_gene": _most_common(a["mapped_gene"]) or "",
            "context": _most_common(a["context"]) or "",
            "risk_alleles": _risk_alleles(a["risk"]),
            "risk_alleles_by_trait": {t: _risk_alleles(v) for t, v in a["risk_by_trait"].items()},
            "raw_risk": sorted(set(a["risk"]))[:3],
        }
    return facts


def _gene_bucket(g: Gene, flank: int, chrom_len: dict[str, int]) -> tuple[str, int, int]:
    return (g.chrom, max(0, g.start - 1 - flank), min(chrom_len[g.chrom], g.end + flank))


def _selection(
    rsids: Iterable[str],
    facts: dict[str, dict],
    genes: dict[str, Gene] | None,
    flank: int,
    chrom_len: dict[str, int],
    intergenic_policy: str = "variant_window",
) -> dict:
    """Buckets needed to cover one set of rsIDs."""
    rsids = list(rsids)
    gene_buckets: dict[str, tuple[str, int, int]] = {}
    missing_genes: set[str] = set()
    for rsid in rsids:
        f = facts[rsid]
        for gid in f["gene_ids"]:
            if genes is None:
                continue
            g = genes.get(gid)
            if g is None:
                missing_genes.add(gid)
                continue
            bucket = _gene_bucket(g, flank, chrom_len)
            if f["mapping"] == "flanking_genes" and intergenic_policy == "variant_window":
                pos0 = (f["pos"] or 0) - 1
                if not (f["chrom"] == bucket[0] and bucket[1] <= pos0 < bucket[2]):
                    continue  # nearest gene is annotation only; the variant gets its own window below
            gene_buckets[gid] = bucket

    by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for chrom, s, e in gene_buckets.values():
        by_chrom[chrom].append((s, e))
    gene_merged = {c: merge_intervals(v) for c, v in by_chrom.items()}

    covered_by: dict[str, str] = {}
    windows: dict[str, tuple[str, int, int]] = {}
    for rsid in rsids:
        f = facts[rsid]
        if f["chrom"] is None or f["pos"] is None:
            covered_by[rsid] = "no_position"
            continue
        if f["chrom"] not in chrom_len:
            covered_by[rsid] = "chrom_not_in_scope"
            continue
        pos0 = f["pos"] - 1
        if _contains(gene_merged.get(f["chrom"], []), pos0):
            covered_by[rsid] = "gene_bucket"
        else:
            covered_by[rsid] = "variant_window"
            windows[rsid] = (f["chrom"], max(0, pos0 - flank), min(chrom_len[f["chrom"]], pos0 + 1 + flank))
            by_chrom[f["chrom"]].append(windows[rsid][1:])
    regions = {c: merge_intervals(v) for c, v in by_chrom.items()}
    return {
        "gene_regions": gene_merged,
        "gene_buckets": gene_buckets,
        "missing_genes": missing_genes,
        "variant_windows": windows,
        "covered_by": covered_by,
        "regions": regions,
    }


def _write_tsv(path: Path, columns: list[str], rows: Iterable[dict]) -> None:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, delimiter="\t", lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    atomic_write_text(path, buf.getvalue())


def bed_chrom(chrom: str, prefix: str) -> str:
    if chrom == "MT" and prefix == "chr":
        return "chrM"  # UCSC/GATK hg38 naming
    return f"{prefix}{chrom}"


def _write_bed(path: Path, regions: dict[str, list[tuple[int, int]]], *, prefix: str, name: str, chrom_order: list[str]) -> None:
    lines = []
    for chrom in chrom_order:
        for s, e in regions.get(chrom, []):
            lines.append(f"{bed_chrom(chrom, prefix)}\t{s}\t{e}\t{name}\n")
    atomic_write_text(path, "".join(lines))


def _frac(num: float, den: float) -> float | None:
    return round(num / den, 6) if den else None


def run_annotation(*, config: WorkflowConfig, snp_sets_path: str | Path, associations_path: str | Path, artifacts: ArtifactStore) -> dict:
    cfg = config.annotation
    chrom_order = list(dict.fromkeys(normalize_chrom(c) for c in cfg.chromosomes))
    unknown = [c for c in chrom_order if c not in GRCH38_CHROM_LENGTHS]
    if unknown:
        raise ValueError(f"annotation.chromosomes contains unknown GRCh38 chromosomes: {unknown}")
    chrom_len = {c: GRCH38_CHROM_LENGTHS[c] for c in chrom_order}
    genome_bp = sum(chrom_len.values())

    targets = target_map(config.input.target_traits)
    names = {t["target_id"]: t["target_trait"] for t in targets}
    rsids_by_target: dict[str, set[str]] = {t["target_id"]: set() for t in targets}
    for row in iter_parquet_rows(snp_sets_path, columns=["target_id", "rsid"]):
        rsids_by_target[row["target_id"]].add(row["rsid"])
    union = set().union(*rsids_by_target.values()) if rsids_by_target else set()
    targets_of: dict[str, list[str]] = defaultdict(list)
    for tid, rs in rsids_by_target.items():
        for r in rs:
            targets_of[r].append(tid)

    facts = collect_variant_facts(associations_path, union)
    genes = None
    gtf_info = None
    if cfg.gene_gtf is not None:
        genes = read_gtf_genes(cfg.gene_gtf, chromosomes=chrom_order, biotypes=cfg.gene_biotypes)
        gtf_info = {"path": str(cfg.gene_gtf), "sha256": sha256_file(cfg.gene_gtf), "genes_in_scope": len(genes)}

    # Denominator: the gene-bucketed genome = every in-scope gene +/- flank.
    scope = None
    if genes is not None:
        all_by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for g in genes.values():
            all_by_chrom[g.chrom].append(_gene_bucket(g, cfg.flank_bp, chrom_len)[1:])
        all_merged = {c: merge_intervals(v) for c, v in all_by_chrom.items()}
        scope = {"gene_buckets": len(genes), "gene_bucket_bp": sum(total_bp(v) for v in all_merged.values())}

    def summarize(sel: dict, rsids: set[str]) -> dict:
        selected_bp = sum(total_bp(v) for v in sel["regions"].values())
        gene_bp = sum(total_bp(v) for v in sel["gene_regions"].values())
        cov = Counter(sel["covered_by"][r] for r in rsids)
        gene_ids_needed = {gid for r in rsids for gid in facts[r]["gene_ids"]}
        out = {
            "rsids": len(rsids),
            "rsids_with_position": sum(1 for r in rsids if sel["covered_by"][r] in {"gene_bucket", "variant_window"}),
            "rsids_not_in_any_region": sum(1 for r in rsids if sel["covered_by"][r] not in {"gene_bucket", "variant_window"}),
            "rsids_by_mapping": dict(sorted(Counter(facts[r]["mapping"] for r in rsids).items())),
            "rsids_by_coverage": dict(sorted(cov.items())),
            "catalog_mapped_gene_ids": len(gene_ids_needed),
            "gene_buckets": len(sel["gene_buckets"]),
            "genes_missing_from_gtf": len(sel["missing_genes"]),
            "variant_windows": len(sel["variant_windows"]),
            "merged_regions": sum(len(v) for v in sel["regions"].values()),
            "selected_bp": selected_bp,
            "selected_gene_bucket_bp": gene_bp,
            "variant_window_bp_outside_gene_buckets": selected_bp - gene_bp,
            "fraction_of_genome_bp": _frac(selected_bp, genome_bp),
        }
        if scope is not None:
            out["fraction_of_gene_buckets"] = _frac(len(sel["gene_buckets"]), scope["gene_buckets"])
            # Gene-bucket bp only: variant windows can lie outside every gene bucket, so they are not part of
            # this denominator and are reported separately above.
            out["fraction_of_gene_bucket_bp"] = _frac(gene_bp, scope["gene_bucket_bp"])
        return out

    union_sel = _selection(union, facts, genes, cfg.flank_bp, chrom_len, cfg.intergenic_policy)
    per_target = {}
    per_target_sel = {}
    for tid, rs in rsids_by_target.items():
        sel = _selection(rs, facts, genes, cfg.flank_bp, chrom_len, cfg.intergenic_policy)
        per_target_sel[tid] = sel
        per_target[tid] = {"target_trait": names[tid], **summarize(sel, rs)}

    # --- artifacts --------------------------------------------------------------------------------
    gene_name = (lambda gid: genes[gid].gene_name if genes and gid in genes else "")
    variant_rows = []
    for rsid in sorted(union, key=lambda r: int(r[2:])):
        f = facts[rsid]
        flank = f["flank"] or (None, None, None, None)
        variant_rows.append({
            "rsid": rsid,
            "target_ids": sorted(targets_of[rsid]),
            "target_traits": [names[t] for t in sorted(targets_of[rsid])],
            "chrom": f["chrom"],
            "pos_grch38": f["pos"],
            "position_conflict": f["position_conflict"],
            "mapping": f["mapping"],
            "gene_ids": f["gene_ids"],
            "gene_names": [gene_name(g) or g for g in f["gene_ids"]] if genes else [],
            "catalog_mapped_gene": f["mapped_gene"],
            "upstream_gene_id": flank[0],
            "upstream_gene_distance": flank[1],
            "downstream_gene_id": flank[2],
            "downstream_gene_distance": flank[3],
            "context": f["context"],
            "gwas_risk_alleles": f["risk_alleles"],
            "covered_by": union_sel["covered_by"][rsid],
        })

    import pyarrow as pa

    variant_schema = pa.schema([
        ("rsid", pa.string()), ("target_ids", pa.list_(pa.string())), ("target_traits", pa.list_(pa.string())),
        ("chrom", pa.string()), ("pos_grch38", pa.int64()), ("position_conflict", pa.bool_()), ("mapping", pa.string()),
        ("gene_ids", pa.list_(pa.string())), ("gene_names", pa.list_(pa.string())), ("catalog_mapped_gene", pa.string()),
        ("upstream_gene_id", pa.string()), ("upstream_gene_distance", pa.int64()),
        ("downstream_gene_id", pa.string()), ("downstream_gene_distance", pa.int64()),
        ("context", pa.string()), ("gwas_risk_alleles", pa.list_(pa.string())), ("covered_by", pa.string()),
    ])
    write_parquet_rows(artifacts.path("annotation/variant_annotation.parquet"), schema=variant_schema, rows=variant_rows)
    flat = [
        {k: (",".join(v) if isinstance(v, list) else ("" if v is None else v)) for k, v in r.items()} for r in variant_rows
    ]
    _write_tsv(artifacts.path("annotation/variant_annotation.tsv"), [f.name for f in variant_schema], flat)

    if genes is not None:
        gene_targets: dict[str, set[str]] = defaultdict(set)
        gene_rsids: dict[str, set[str]] = defaultdict(set)
        for rsid in union:
            f = facts[rsid]
            for gid in f["gene_ids"]:
                bucket = union_sel["gene_buckets"].get(gid)
                if bucket is None:
                    continue
                inside = f["mapping"] == "within_gene" or (
                    f["chrom"] == bucket[0] and f["pos"] is not None and bucket[1] <= f["pos"] - 1 < bucket[2]
                )
                if inside:  # flanking rsIDs far from the gene are covered by their own window instead
                    gene_targets[gid].update(targets_of[rsid])
                    gene_rsids[gid].add(rsid)
        gene_rows = []
        for gid, (chrom, s, e) in sorted(union_sel["gene_buckets"].items(), key=lambda kv: (chrom_order.index(kv[1][0]), kv[1][1])):
            g = genes[gid]
            gene_rows.append({
                "gene_id": gid, "gene_name": g.gene_name, "biotype": g.biotype, "chrom": chrom,
                "gene_start": g.start, "gene_end": g.end, "bucket_start0": s, "bucket_end": e,
                "target_ids": ",".join(sorted(gene_targets[gid])), "n_target_rsids": len(gene_rsids[gid]),
            })
        _write_tsv(artifacts.path("annotation/gene_buckets.tsv"), list(gene_rows[0].keys()) if gene_rows else
                   ["gene_id", "gene_name", "biotype", "chrom", "gene_start", "gene_end", "bucket_start0", "bucket_end", "target_ids", "n_target_rsids"],
                   gene_rows)

    if genes is not None:
        # The complete gene-bucket scheme the WGS data is organised into, with the PoC selection marked.
        # Consumed by the bioinformatics team (bucket definition) and by the blog's bucket figure.
        sel_targets: dict[str, set[str]] = defaultdict(set)
        for tid, sel in per_target_sel.items():
            for gid in sel["gene_buckets"]:
                sel_targets[gid].add(tid)
        scheme_cols = ["gene_id", "gene_name", "biotype", "chrom", "gene_start", "gene_end", "bucket_start0", "bucket_end",
                       "selected", "target_ids"]
        scheme = io.StringIO()
        w = csv.writer(scheme, delimiter="\t", lineterminator="\n")
        w.writerow(scheme_cols)
        for g in sorted(genes.values(), key=lambda g: (chrom_order.index(g.chrom), g.start, g.gene_id)):
            _, b0, b1 = _gene_bucket(g, cfg.flank_bp, chrom_len)
            tids = sorted(sel_targets.get(g.gene_id, ()))
            w.writerow([g.gene_id, g.gene_name, g.biotype, g.chrom, g.start, g.end, b0, b1, "yes" if tids else "no", ",".join(tids)])
        artifacts.write_bytes("annotation/gene_bucket_scheme.tsv.gz", gzip.compress(scheme.getvalue().encode("utf-8"), mtime=0))

    prefix = cfg.bed_chrom_prefix
    _write_bed(artifacts.path("annotation/selected_regions.bed"), union_sel["regions"], prefix=prefix, name="output1_union", chrom_order=chrom_order)
    for tid, sel in per_target_sel.items():
        _write_bed(artifacts.path(f"annotation/selected_regions.{tid}.bed"), sel["regions"], prefix=prefix, name=tid, chrom_order=chrom_order)

    uncovered = [
        {"rsid": r, "target_ids": ",".join(sorted(targets_of[r])), "reason": union_sel["covered_by"][r],
         "catalog_mapped_gene": facts[r]["mapped_gene"], "catalog_risk_allele_examples": ";".join(facts[r]["raw_risk"])}
        for r in sorted(union, key=lambda r: int(r[2:])) if union_sel["covered_by"][r] not in {"gene_bucket", "variant_window"}
    ]
    _write_tsv(artifacts.path("annotation/uncovered_rsids.tsv"),
               ["rsid", "target_ids", "reason", "catalog_mapped_gene", "catalog_risk_allele_examples"], uncovered)

    # Risk alleles restricted to the GWAS traits that put the rsID into each target (used by the export's
    # allele sanity check; pooling over all traits makes "consistent" almost automatic for many rsIDs).
    risk_rows = []
    for row in iter_parquet_rows(snp_sets_path, columns=["target_id", "rsid", "matching_gwas_traits"]):
        by_trait = facts[row["rsid"]]["risk_alleles_by_trait"]
        alleles = sorted({a for t in row["matching_gwas_traits"] for a in by_trait.get(t, [])})
        risk_rows.append({"target_id": row["target_id"], "rsid": row["rsid"], "risk_alleles": alleles})
    write_parquet_rows(
        artifacts.path("annotation/target_risk_alleles.parquet"),
        schema=pa.schema([("target_id", pa.string()), ("rsid", pa.string()), ("risk_alleles", pa.list_(pa.string()))]),
        rows=risk_rows,
    )

    chrom_rows = []
    for chrom in chrom_order:
        row = {"chrom": chrom, "length_bp": chrom_len[chrom], "selected_bp_union": total_bp(union_sel["regions"].get(chrom, []))}
        for tid, sel in per_target_sel.items():
            row[f"selected_bp_{tid}"] = total_bp(sel["regions"].get(chrom, []))
        chrom_rows.append(row)
    _write_tsv(artifacts.path("annotation/per_chromosome.tsv"), list(chrom_rows[0].keys()), chrom_rows)

    overlap = Counter(len(targets_of[r]) for r in union)
    combos = Counter(",".join(sorted(targets_of[r])) for r in union)
    top_genes = {}
    for tid, rs in rsids_by_target.items():
        c = Counter()
        for r in rs:
            f = facts[r]
            if f["mapping"] == "within_gene":
                for gid in f["gene_ids"]:
                    c[gid] += 1
        top_genes[tid] = [
            {"gene_id": gid, "gene_name": (genes[gid].gene_name if genes and gid in genes else gid), "rsids": n,
             "gene_length_bp": (genes[gid].end - genes[gid].start + 1) if genes and gid in genes else None}
            for gid, n in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[:15]
        ]
    summary = {
        "annotation_version": ANNOTATION_VERSION,
        "assembly": "GRCh38",
        "flank_bp": cfg.flank_bp,
        "intergenic_policy": cfg.intergenic_policy,
        "gene_biotypes": cfg.gene_biotypes,
        "chromosomes": chrom_order,
        "genome_bp": genome_bp,
        "gene_intervals_available": genes is not None,
        "gtf": gtf_info,
        "scope": scope,
        "union": summarize(union_sel, union),
        "rsids_by_number_of_targets": {str(k): v for k, v in sorted(overlap.items())},
        "rsids_by_target_combination": dict(sorted(combos.items(), key=lambda kv: (-kv[1], kv[0]))),
        "top_genes_by_target": top_genes,
        "per_target": per_target,
        "notes": [
            "Fractions describe selection scope for the PoC, not measured compute/storage savings.",
            "rsIDs without a Catalog position (mostly indels) cannot be placed in a region; see uncovered_rsids.tsv.",
            "Positions and gene mapping are taken from the GWAS Catalog release (GRCh38, Ensembl).",
        ],
    }
    artifacts.write_json("annotation/summary.json", summary)
    return summary
