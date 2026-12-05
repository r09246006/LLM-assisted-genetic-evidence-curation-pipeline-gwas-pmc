"""Reference implementation of the RAG retrieval contract for Output 2.

The production RAG service lives in another workstream. This module documents and tests the contract the
evidence dataset is designed for. The mobile app sends::

    {"topic": "hyperlipidemia", "message": "...", "variants": ["rs7412-CT", "rs429358-TT"]}

and retrieval proceeds topic -> rsID -> genotype: a finding is returned when its allele is one of the
user's two alleles. Allele letters are compared as written in the source article; strand is NOT
harmonised here (see ``allele_check`` in the export / expert review sheet).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

VARIANT_RE = re.compile(r"^(rs[1-9][0-9]*)-([ACGT])([ACGT])$", re.IGNORECASE)


def parse_variant(token: str) -> tuple[str, tuple[str, str]]:
    m = VARIANT_RE.fullmatch(token.strip())
    if not m:
        raise ValueError(f"variant must look like rs123-AG, got {token!r}")
    return m.group(1).lower(), (m.group(2).upper(), m.group(3).upper())


def load_findings(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def match_findings(findings: list[dict], *, topic: str, variants: list[str]) -> list[dict]:
    wanted = dict(parse_variant(v) for v in variants)
    topic_key = topic.strip().casefold()
    out = []
    for f in findings:
        if f["topic"].casefold() != topic_key:
            continue
        genotype = wanted.get(f["rsid"])
        if genotype is None or f["allele"] not in genotype:
            continue
        copies = genotype.count(f["allele"])
        out.append({**f, "user_genotype": "".join(genotype), "allele_copies": copies})
    out.sort(key=lambda f: (f["rsid"], f["pmcid"], f["allele"]))
    return out
