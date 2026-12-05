from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def fingerprint(value: Any) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def atomic_write_text(path: str | Path, text: str) -> Path:
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str | Path, value: Any, *, indent: int = 2) -> Path:
    text = json.dumps(value, ensure_ascii=False, indent=indent, sort_keys=True) + "\n"
    return atomic_write_text(path, text)


def bounded_thread_map(fn, items, *, max_workers: int, max_pending: int | None = None):
    """Yield fn(item) results while bounding queued futures for very large task sets."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    if max_workers < 1:
        raise ValueError("max_workers must be >= 1")
    pending_limit = max_pending or max(max_workers * 4, 1)
    iterator = iter(items)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        pending = set()
        for _ in range(pending_limit):
            try:
                item = next(iterator)
            except StopIteration:
                break
            pending.add(executor.submit(fn, item))
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
            for _ in range(len(done)):
                try:
                    item = next(iterator)
                except StopIteration:
                    break
                pending.add(executor.submit(fn, item))
