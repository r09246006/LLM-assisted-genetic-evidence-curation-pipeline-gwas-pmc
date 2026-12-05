from __future__ import annotations

import json
from pathlib import Path

from gwas_pmc.extraction.runner import TASK_TYPE, iter_study_pairs, task_key
from gwas_pmc.schemas.extraction import StudyExtraction
from gwas_pmc.parquet_io import write_parquet_rows
from gwas_pmc.state import ArtifactStore, TaskLedger


def deterministic_keep(extraction: StudyExtraction) -> tuple[bool, dict[str, bool]]:
    a = extraction.association_assessment
    predicates = {
        "status_relevant": a.status == "relevant",
        "variant_type_substitution": a.variant_type == "substitution",
        "allele_details_nonempty": len(a.allele_details) > 0,
    }
    return all(predicates.values()), predicates


def run_deterministic_filter(*, pairs_path: str | Path, ledger: TaskLedger, artifacts: ArtifactStore) -> dict:
    try:
        import pyarrow as pa
    except ImportError as exc:
        raise RuntimeError("pyarrow is required for filter artifacts") from exc

    counts = {"decisions": 0, "kept": 0}

    def decision_rows():
        for pair in iter_study_pairs(pairs_path):
            try:
                task = ledger.get(TASK_TYPE, task_key(pair))
            except KeyError:
                continue
            if task.state != "succeeded" or not task.output_path:
                continue
            payload = json.loads(Path(task.output_path).read_text(encoding="utf-8"))
            extraction = StudyExtraction.model_validate(payload["review"])
            keep, predicates = deterministic_keep(extraction)
            counts["decisions"] += 1
            counts["kept"] += int(keep)
            yield {
                "target_id": pair["target_id"],
                "target_trait": pair["target_trait"],
                "rsid": pair["rsid"],
                "pmcid": pair["pmcid"],
                "kept": keep,
                **predicates,
            }

    schema = pa.schema([
        ("target_id", pa.string()), ("target_trait", pa.string()), ("rsid", pa.string()), ("pmcid", pa.string()),
        ("kept", pa.bool_()), ("status_relevant", pa.bool_()),
        ("variant_type_substitution", pa.bool_()), ("allele_details_nonempty", pa.bool_()),
    ])
    path = artifacts.path("filter/decisions.parquet")
    write_parquet_rows(path, schema=schema, rows=decision_rows())
    return {**counts, "path": str(path)}

