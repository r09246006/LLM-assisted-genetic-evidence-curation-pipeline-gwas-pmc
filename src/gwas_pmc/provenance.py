from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from gwas_pmc import __version__
from gwas_pmc.config import WorkflowConfig
from gwas_pmc.pmc.parser import PARSER_VERSION
from gwas_pmc.prompt_templates import CURRENT_PROMPTS, load_prompt
from gwas_pmc.schemas.classification import SCHEMA_VERSION as CLASSIFICATION_SCHEMA_VERSION, TraitClassificationBatch
from gwas_pmc.schemas.extraction import SCHEMA_VERSION as EXTRACTION_SCHEMA_VERSION, StudyExtraction
from gwas_pmc.state import TaskLedger
from gwas_pmc.util import atomic_write_json, fingerprint, sha256_file, sha256_text


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def build_manifest(config: WorkflowConfig, *, config_path: Path, ledger: TaskLedger, project_root: Path) -> dict:
    resolved = config.resolved_dict()
    prompt_hashes = {name.removesuffix(".txt"): sha256_text(load_prompt(name)) for name in CURRENT_PROMPTS}
    schema_hashes = {
        CLASSIFICATION_SCHEMA_VERSION: fingerprint(TraitClassificationBatch.model_json_schema()),
        EXTRACTION_SCHEMA_VERSION: fingerprint(StudyExtraction.model_json_schema()),
    }
    return {
        "workflow_version": __version__,
        "git_commit": git_commit(project_root),
        "generated_at": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "config_path": str(config_path),
        "resolved_config": resolved,
        "config_sha256": fingerprint(resolved),
        "gwas_archive_sha256": sha256_file(config.input.gwas_archive) if config.input.gwas_archive.exists() else None,
        "prompt_hashes": prompt_hashes,
        "schema_hashes": schema_hashes,
        "pmc_parser_version": PARSER_VERSION,
        "model": {
            "base_url": config.llm.base_url,
            "model": config.llm.model,
            "model_revision": config.llm.model_revision,
            "tokenizer": config.llm.tokenizer,
            "tokenizer_revision": config.llm.tokenizer_revision,
            "context_window": config.llm.context_window,
            "temperature": config.llm.temperature,
            "separate_reasoning": config.llm.separate_reasoning,
            "extra_request_body": config.llm.extra_request_body,
            "classification_request_body": config.llm.request_body_for("classification"),
            "extraction_request_body": config.llm.request_body_for("extraction"),
            "use_json_schema_response_format": config.llm.use_json_schema_response_format,
        },
        "software": {
            "pydantic": package_version("pydantic"),
            "requests": package_version("requests"),
            "json-repair": package_version("json-repair"),
            "pyarrow": package_version("pyarrow"),
            "transformers": package_version("transformers"),
        },
        "task_summary": ledger.summary(),
    }


def write_manifest(path: Path, manifest: dict) -> None:
    atomic_write_json(path, manifest)


def write_failure_summary(path: Path, ledger: TaskLedger, keys: dict | None = None) -> None:
    """Failed tasks behind the current outputs (``keys`` per task type; None = all). Articles longer than the model
    context are listed separately: they are excluded by design, not failures."""
    failures = ledger.rows(state="failed")
    if keys:
        failures = [f for f in failures if keys.get(f["task_type"]) is None or f["task_key"] in keys[f["task_type"]]]
    too_long = [f for f in failures if f["task_type"] == "study_extraction" and
                ledger.last_attempt_metadata(f["task_type"], f["task_key"]).get("error_type") == "ContextOverflowError"]
    failures = [f for f in failures if f not in too_long]
    atomic_write_json(path, {"failed_task_count": len(failures), "tasks": failures,
                             "excluded_exceeds_context": [f["task_key"] for f in too_long]})
