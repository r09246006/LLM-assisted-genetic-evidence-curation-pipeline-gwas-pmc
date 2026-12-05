from __future__ import annotations

from pathlib import Path
from typing import Any

from gwas_pmc.util import atomic_write_bytes, atomic_write_json, atomic_write_text, sha256_file


class ArtifactStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, *parts: str) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def write_json(self, relative: str, value: Any) -> tuple[Path, str]:
        path = self.path(relative)
        atomic_write_json(path, value)
        return path, sha256_file(path)

    def write_text(self, relative: str, value: str) -> tuple[Path, str]:
        path = self.path(relative)
        atomic_write_text(path, value)
        return path, sha256_file(path)

    def write_bytes(self, relative: str, value: bytes) -> tuple[Path, str]:
        path = self.path(relative)
        atomic_write_bytes(path, value)
        return path, sha256_file(path)
