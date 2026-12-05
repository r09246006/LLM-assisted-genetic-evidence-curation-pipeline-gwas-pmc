from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable, Iterator


def require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for Parquet workflow artifacts") from exc
    return pa, pq


def iter_parquet_rows(path: str | Path, *, columns: list[str] | None = None, batch_size: int = 4096) -> Iterator[dict]:
    _, pq = require_pyarrow()
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(columns=columns, batch_size=batch_size):
        yield from batch.to_pylist()


def parquet_num_rows(path: str | Path) -> int:
    _, pq = require_pyarrow()
    return int(pq.ParquetFile(path).metadata.num_rows)


def write_parquet_rows(
    path: str | Path,
    *,
    schema,
    rows: Iterable[dict],
    batch_size: int = 4096,
    compression: str = "zstd",
) -> Path:
    pa, pq = require_pyarrow()
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    writer = pq.ParquetWriter(tmp, schema=schema, compression=compression)
    try:
        batch: list[dict] = []
        for row in rows:
            batch.append(row)
            if len(batch) >= batch_size:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        writer.close()
        os.replace(tmp, dest)
        return dest
    except Exception:
        writer.close()
        tmp.unlink(missing_ok=True)
        raise


def iter_parquet_rows_where(
    path: str | Path,
    *,
    column: str,
    value,
    columns: list[str] | None = None,
    batch_size: int = 4096,
):
    try:
        import pyarrow.dataset as ds
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for Parquet workflow artifacts") from exc
    dataset = ds.dataset(str(path), format="parquet")
    scanner = dataset.scanner(columns=columns, filter=ds.field(column) == value, batch_size=batch_size)
    for batch in scanner.to_batches():
        yield from batch.to_pylist()
