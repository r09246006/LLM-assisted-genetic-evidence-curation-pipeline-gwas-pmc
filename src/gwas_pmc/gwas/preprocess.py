from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import sqlite3
import tarfile
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from gwas_pmc.config import GwasConfig
from gwas_pmc.util import atomic_write_json, sha256_file

RSID_RE = re.compile(r"^rs([1-9][0-9]*)$", re.IGNORECASE)

STAGE_VERSION = 3  # v3: stats.json adds the distinct-study histogram over all eligible rsIDs

# Optional Catalog columns carried through as provenance/annotation (source column -> artifact column).
# v2 adds genomic position, Ensembl gene mapping and risk-allele columns needed for rsID -> gene/region
# annotation (Output 1 -> WGS bucketing) and for allele sanity checks during expert review.
OPTIONAL_COLUMN_MAP = [
    ("PUBMEDID", "pubmedid"),
    ("STUDY", "study"),
    ("FIRST AUTHOR", "first_author"),
    ("DATE", "study_date"),
    ("MAPPED_TRAIT", "mapped_trait"),
    ("MAPPED_TRAIT_URI", "mapped_trait_uri"),
    ("CHR_ID", "chr_id"),
    ("CHR_POS", "chr_pos"),
    ("REGION", "region"),
    ("REPORTED GENE(S)", "reported_genes"),
    ("MAPPED_GENE", "mapped_gene"),
    ("SNP_GENE_IDS", "snp_gene_ids"),
    ("UPSTREAM_GENE_ID", "upstream_gene_id"),
    ("DOWNSTREAM_GENE_ID", "downstream_gene_id"),
    ("UPSTREAM_GENE_DISTANCE", "upstream_gene_distance"),
    ("DOWNSTREAM_GENE_DISTANCE", "downstream_gene_distance"),
    ("CONTEXT", "context"),
    ("INTERGENIC", "intergenic"),
    ("STRONGEST SNP-RISK ALLELE", "strongest_snp_risk_allele"),
    ("RISK ALLELE FREQUENCY", "risk_allele_frequency"),
    ("OR or BETA", "or_or_beta"),
]
SELECTED_OPTIONAL_COLUMNS = [src for src, _ in OPTIONAL_COLUMN_MAP]
OPTIONAL_ARTIFACT_COLUMNS = [dst for _, dst in OPTIONAL_COLUMN_MAP]


@dataclass(frozen=True)
class NormalizedGwasRow:
    source_row: int
    original_rsid: str
    rsid: str
    disease_trait: str
    p_value: float
    study_accession: str
    extra: dict[str, str]


def classify_rsid_field(snps: str) -> tuple[str | None, str | None]:
    value = (snps or "").strip()
    if RSID_RE.fullmatch(value):
        return value.lower(), None
    rs_tokens = re.findall(r"\brs[0-9]+\b", value, flags=re.IGNORECASE)
    if len(rs_tokens) > 1 or any(sep in value for sep in (";", ",", " x ", " X ", "+", "/")):
        return None, "multi_variant_association"
    return None, "invalid_rsid"


def canonicalize_rsid(row: dict[str, str], original_rsid: str, enabled: bool) -> tuple[str | None, str | None]:
    if not enabled:
        return original_rsid, None
    merged = (row.get("MERGED") or "").strip().lower()
    if merged not in {"1", "true", "yes"}:
        return original_rsid, None
    current = (row.get("SNP_ID_CURRENT") or "").strip()
    if current.lower().startswith("rs"):
        candidate = current.lower()
    elif current.isdigit():
        candidate = "rs" + current
    else:
        return None, "merged_missing_current_rsid"
    if not RSID_RE.fullmatch(candidate):
        return None, "merged_missing_current_rsid"
    return candidate, None


def normalize_row(row: dict[str, str], source_row: int, config: GwasConfig) -> tuple[NormalizedGwasRow | None, str | None]:
    raw_p = (row.get("P-VALUE") or "").strip()
    try:
        p_value = float(raw_p)
    except ValueError:
        return None, "invalid_p_value"
    if not math.isfinite(p_value) or p_value < 0 or p_value > 1:
        return None, "invalid_p_value"
    if p_value > config.p_value_max:
        return None, "above_p_value_threshold"

    original_rsid, reason = classify_rsid_field(row.get("SNPS", ""))
    if reason:
        return None, reason
    assert original_rsid is not None

    rsid, reason = canonicalize_rsid(row, original_rsid, config.canonicalize_merged_rsids)
    if reason:
        return None, reason
    assert rsid is not None

    study_id = (row.get(config.study_id_column) or "").strip()
    if not study_id:
        return None, "missing_study_accession"
    trait = (row.get("DISEASE/TRAIT") or "").strip()
    if not trait:
        return None, "missing_disease_trait"

    extra = {c: (row.get(c) or "").strip() for c in SELECTED_OPTIONAL_COLUMNS}
    return NormalizedGwasRow(source_row, original_rsid, rsid, trait, p_value, study_id, extra), None


def _open_tsv_from_archive(path: Path) -> tuple[tarfile.TarFile, io.TextIOWrapper, str]:
    tf = tarfile.open(path, "r:*")
    members = [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith(('.tsv', '.txt'))]
    if len(members) != 1:
        tf.close()
        raise ValueError(f"expected exactly one TSV/TXT member in GWAS archive, found {len(members)}")
    raw = tf.extractfile(members[0])
    if raw is None:
        tf.close()
        raise OSError(f"could not read archive member {members[0].name}")
    return tf, io.TextIOWrapper(raw, encoding="utf-8", newline=""), members[0].name


def _validate_columns(fieldnames: list[str] | None, config: GwasConfig) -> None:
    fields = set(fieldnames or [])
    required = {"P-VALUE", "SNPS", "DISEASE/TRAIT", config.study_id_column}
    if config.canonicalize_merged_rsids:
        required |= {"MERGED", "SNP_ID_CURRENT"}
    missing = sorted(required - fields)
    if missing:
        raise ValueError(f"GWAS archive is missing required columns: {missing}")


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for Stage 0 Parquet artifacts") from exc
    return pa, pq


def _write_rows_parquet(path: Path, columns: list[tuple[str, object]], rows: Iterable[tuple], batch_size: int = 10000) -> None:
    pa, pq = _require_pyarrow()
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(columns)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    writer = pq.ParquetWriter(tmp, schema=schema, compression="zstd")
    try:
        names = [name for name, _ in columns]
        batch: list[tuple] = []
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                arrays = list(zip(*batch))
                table = pa.Table.from_arrays([pa.array(a, type=schema.field(i).type) for i, a in enumerate(arrays)], names=names)
                writer.write_table(table)
                batch.clear()
        if batch:
            arrays = list(zip(*batch))
            table = pa.Table.from_arrays([pa.array(a, type=schema.field(i).type) for i, a in enumerate(arrays)], names=names)
            writer.write_table(table)
        writer.close()
        os.replace(tmp, path)
    except Exception:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise


def preprocess_gwas(archive_path: str | Path, config: GwasConfig, output_dir: str | Path) -> dict:
    """Stream the Catalog archive, apply approved global filters, and write deterministic Parquet artifacts."""
    archive = Path(archive_path)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scratch = out / ".preprocess.sqlite"
    scratch.unlink(missing_ok=True)

    conn = sqlite3.connect(scratch)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    optional_sql = ",\n          ".join(f"{c} TEXT" for c in OPTIONAL_ARTIFACT_COLUMNS)
    conn.executescript(
        """
        CREATE TABLE eligible_assoc (
          source_row INTEGER NOT NULL,
          original_rsid TEXT NOT NULL,
          rsid TEXT NOT NULL,
          disease_trait TEXT NOT NULL,
          p_value REAL NOT NULL,
          study_accession TEXT NOT NULL,
          __OPT__
        );
        CREATE INDEX idx_assoc_rsid ON eligible_assoc(rsid);
        CREATE TABLE rsid_studies (
          rsid TEXT NOT NULL,
          study_accession TEXT NOT NULL,
          PRIMARY KEY(rsid, study_accession)
        ) WITHOUT ROWID;
        CREATE TABLE early_exclusions (
          source_row INTEGER NOT NULL,
          original_snps TEXT,
          p_value TEXT,
          study_accession TEXT,
          disease_trait TEXT,
          reason TEXT NOT NULL
        );
        """.replace("__OPT__", optional_sql)
    )

    insert_assoc_sql = "INSERT INTO eligible_assoc VALUES (" + ",".join("?" * (6 + len(OPTIONAL_ARTIFACT_COLUMNS))) + ")"
    stats = Counter()
    assoc_buffer: list[tuple] = []
    study_buffer: list[tuple] = []
    excl_buffer: list[tuple] = []

    tf, text, member_name = _open_tsv_from_archive(archive)
    try:
        reader = csv.DictReader(text, delimiter="\t")
        _validate_columns(reader.fieldnames, config)
        for source_row, row in enumerate(reader, start=2):
            stats["total_rows"] += 1
            normalized, reason = normalize_row(row, source_row, config)
            if normalized is None:
                stats[f"excluded_{reason}"] += 1
                excl_buffer.append((
                    source_row,
                    (row.get("SNPS") or "").strip(),
                    (row.get("P-VALUE") or "").strip(),
                    (row.get(config.study_id_column) or "").strip(),
                    (row.get("DISEASE/TRAIT") or "").strip(),
                    reason,
                ))
            else:
                stats["prefilter_eligible_rows"] += 1
                e = normalized.extra
                assoc_buffer.append((
                    normalized.source_row,
                    normalized.original_rsid,
                    normalized.rsid,
                    normalized.disease_trait,
                    normalized.p_value,
                    normalized.study_accession,
                    *(e.get(c, "") for c in SELECTED_OPTIONAL_COLUMNS),
                ))
                study_buffer.append((normalized.rsid, normalized.study_accession))

            if len(assoc_buffer) >= 10000:
                conn.executemany(insert_assoc_sql, assoc_buffer)
                conn.executemany("INSERT OR IGNORE INTO rsid_studies VALUES (?,?)", study_buffer)
                assoc_buffer.clear(); study_buffer.clear()
            if len(excl_buffer) >= 10000:
                conn.executemany("INSERT INTO early_exclusions VALUES (?,?,?,?,?,?)", excl_buffer)
                excl_buffer.clear()
        if assoc_buffer:
            conn.executemany(insert_assoc_sql, assoc_buffer)
            conn.executemany("INSERT OR IGNORE INTO rsid_studies VALUES (?,?)", study_buffer)
        if excl_buffer:
            conn.executemany("INSERT INTO early_exclusions VALUES (?,?,?,?,?,?)", excl_buffer)
        conn.commit()
    finally:
        text.close()
        tf.close()

    conn.execute(
        "CREATE TABLE qualifying_rsids AS SELECT rsid, COUNT(*) AS n_distinct_studies FROM rsid_studies GROUP BY rsid HAVING COUNT(*) >= ?",
        (config.min_distinct_studies_per_rsid,),
    )
    conn.execute("CREATE UNIQUE INDEX idx_q_rsid ON qualifying_rsids(rsid)")
    conn.commit()

    qualifying_rsid_count = conn.execute("SELECT COUNT(*) FROM qualifying_rsids").fetchone()[0]
    qualifying_assoc_count = conn.execute(
        "SELECT COUNT(*) FROM eligible_assoc a JOIN qualifying_rsids q USING(rsid)"
    ).fetchone()[0]
    trait_count = conn.execute(
        "SELECT COUNT(DISTINCT disease_trait) FROM eligible_assoc a JOIN qualifying_rsids q USING(rsid)"
    ).fetchone()[0]
    stats["qualifying_rsids"] = qualifying_rsid_count
    stats["qualifying_association_rows"] = qualifying_assoc_count
    stats["unique_gwas_traits"] = trait_count
    # Distribution behind the >=N distinct-study threshold, over every genome-wide significant single-rsID variant.
    study_histogram = {
        str(n): c for n, c in conn.execute(
            "SELECT n, COUNT(*) FROM (SELECT rsid, COUNT(*) AS n FROM rsid_studies GROUP BY rsid) GROUP BY n ORDER BY n"
        )
    }
    stats["eligible_rsids"] = sum(study_histogram.values())
    stats["excluded_insufficient_distinct_studies"] = stats["prefilter_eligible_rows"] - qualifying_assoc_count

    pa, _ = _require_pyarrow()
    assoc_columns = [
        ("source_row", pa.int64()), ("original_rsid", pa.string()), ("rsid", pa.string()),
        ("disease_trait", pa.string()), ("p_value", pa.float64()), ("study_accession", pa.string()),
        *((c, pa.string()) for c in OPTIONAL_ARTIFACT_COLUMNS),
        ("n_distinct_gwas_studies", pa.int64()),
    ]
    optional_select = ",".join(f"a.{c}" for c in OPTIONAL_ARTIFACT_COLUMNS)
    assoc_rows = conn.execute(
        f"""SELECT a.source_row,a.original_rsid,a.rsid,a.disease_trait,a.p_value,a.study_accession,
                  {optional_select},
                  q.n_distinct_studies
           FROM eligible_assoc a JOIN qualifying_rsids q USING(rsid)
           ORDER BY a.rsid,a.source_row"""
    )
    _write_rows_parquet(out / "associations.parquet", assoc_columns, assoc_rows)

    rsid_columns = [("rsid", pa.string()), ("n_distinct_gwas_studies", pa.int64())]
    _write_rows_parquet(
        out / "rsid_summary.parquet",
        rsid_columns,
        conn.execute("SELECT rsid,n_distinct_studies FROM qualifying_rsids ORDER BY rsid"),
    )

    trait_columns = [("disease_trait", pa.string())]
    _write_rows_parquet(
        out / "traits.parquet",
        trait_columns,
        conn.execute(
            "SELECT DISTINCT disease_trait FROM eligible_assoc a JOIN qualifying_rsids q USING(rsid) ORDER BY disease_trait"
        ),
    )

    exclusion_columns = [
        ("source_row", pa.int64()), ("original_snps", pa.string()), ("p_value", pa.string()),
        ("study_accession", pa.string()), ("disease_trait", pa.string()), ("reason", pa.string()),
        ("n_distinct_gwas_studies", pa.int64()),
    ]

    def exclusion_rows() -> Iterator[tuple]:
        for r in conn.execute(
            "SELECT source_row,original_snps,p_value,study_accession,disease_trait,reason FROM early_exclusions ORDER BY source_row"
        ):
            yield (*r, None)
        for r in conn.execute(
            """SELECT a.source_row,a.original_rsid,CAST(a.p_value AS TEXT),a.study_accession,a.disease_trait,
                      'insufficient_distinct_studies', c.n
               FROM eligible_assoc a
               JOIN (SELECT rsid,COUNT(*) AS n FROM rsid_studies GROUP BY rsid) c USING(rsid)
               LEFT JOIN qualifying_rsids q USING(rsid)
               WHERE q.rsid IS NULL ORDER BY a.source_row"""
        ):
            yield tuple(r)

    _write_rows_parquet(out / "exclusions.parquet", exclusion_columns, exclusion_rows())

    summary = {
        "stage_version": STAGE_VERSION,
        "source_archive": str(archive.resolve()),
        "source_archive_sha256": sha256_file(archive),
        "archive_member": member_name,
        "parameters": {
            "p_value_max": config.p_value_max,
            "min_distinct_studies_per_rsid": config.min_distinct_studies_per_rsid,
            "study_id_column": config.study_id_column,
            "canonicalize_merged_rsids": config.canonicalize_merged_rsids,
            "multi_variant_policy": config.multi_variant_policy,
        },
        "counts": dict(sorted(stats.items())),
        "rsids_by_distinct_gwas_studies": study_histogram,
    }
    atomic_write_json(out / "stats.json", summary)
    conn.close()
    scratch.unlink(missing_ok=True)
    wal = Path(str(scratch) + "-wal"); shm = Path(str(scratch) + "-shm")
    wal.unlink(missing_ok=True); shm.unlink(missing_ok=True)
    return summary
