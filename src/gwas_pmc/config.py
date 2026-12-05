from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Environment-variable *names* only. Upper-case by convention; this also rejects the common
# mistake of pasting a secret value (e-mail address, hex API key) into an *_env field.
ENV_VAR_NAME_RE = re.compile(r"^[A-Z_][A-Z0-9_]*$")

RESERVED_REQUEST_KEYS = {"model", "messages", "max_tokens", "temperature", "response_format", "separate_reasoning"}


def _validate_env_name(value: str) -> str:
    if not ENV_VAR_NAME_RE.fullmatch(value):
        raise ValueError(
            f"{value!r} is not an environment-variable name. *_env fields name the variable that holds "
            "the secret (e.g. NCBI_API_KEY); never put the secret itself in YAML"
        )
    return value


def _validate_extra_body(value: dict[str, Any]) -> dict[str, Any]:
    overlap = sorted(RESERVED_REQUEST_KEYS & set(value))
    if overlap:
        raise ValueError(f"extra_request_body may not override reserved keys: {overlap}")
    return value


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TargetTrait(StrictModel):
    """One application target. ``definition`` holds short, expert-authored screening criteria.

    The definition is deliberately free text rather than an include/exclude rule list: the LLM performs
    rapid initial screening against the expert's intent, and experts confirm or override the result
    (see ``snp_sets.overrides_csv``).
    """

    name: str = Field(min_length=1)
    definition: str | None = None
    search_term: str | None = Field(
        default=None,
        description="PubMed Central query clause combined as '<search_term> AND <rsID>'. Defaults to name.",
    )

    @field_validator("name", "definition", "search_term")
    @classmethod
    def strip_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        return value or None

    @property
    def pmc_term(self) -> str:
        return self.search_term or self.name


class InputConfig(StrictModel):
    gwas_archive: Path
    target_traits: list[TargetTrait] = Field(min_length=1)

    @field_validator("target_traits", mode="before")
    @classmethod
    def coerce_targets(cls, values):
        if not isinstance(values, list):
            return values
        return [{"name": v} if isinstance(v, str) else v for v in values]

    @field_validator("target_traits")
    @classmethod
    def validate_targets(cls, values: list[TargetTrait]) -> list[TargetTrait]:
        if any(not v.name for v in values):
            raise ValueError("target_traits may not contain blank values")
        folded = [v.name.casefold() for v in values]
        if len(set(folded)) != len(folded):
            raise ValueError("target_traits must be unique ignoring case")
        return values

    @property
    def target_names(self) -> list[str]:
        return [t.name for t in self.target_traits]


class GwasConfig(StrictModel):
    p_value_max: float = Field(default=5e-8, gt=0)
    min_distinct_studies_per_rsid: int = Field(default=4, ge=1)
    study_id_column: Literal["STUDY ACCESSION"] = "STUDY ACCESSION"
    canonicalize_merged_rsids: bool = True
    multi_variant_policy: Literal["exclude"] = "exclude"


class ClassificationConfig(StrictModel):
    batch_size: int = Field(default=32, ge=1)
    concurrency: int = Field(default=4, ge=1)
    max_attempts: int = Field(default=3, ge=1)
    output_token_cap: int = Field(default=4096, ge=256)
    context_safety_margin: int = Field(default=256, ge=0)
    # Merged over llm.extra_request_body for this stage only (e.g. {reasoning_effort: medium}).
    extra_request_body: dict[str, Any] = Field(default_factory=dict)
    # Majority vote. Every GWAS trait is classified in `replicates` independent runs: run 1 in alphabetical order,
    # each later run in its own reproducible shuffled order (so a trait gets a different batch, position and
    # neighbours). A (trait, target) label is kept only when at least `min_votes` runs propose it; the others are
    # recorded in classification/votes.parquet for analysis and never reach Output 1.
    replicates: int = Field(default=3, ge=1)
    min_votes: int = Field(default=2, ge=1)

    @field_validator("extra_request_body")
    @classmethod
    def validate_extra_request_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_extra_body(value)

    @model_validator(mode="after")
    def validate_votes(self) -> "ClassificationConfig":
        if self.min_votes > self.replicates:
            raise ValueError("classification min_votes cannot exceed replicates")
        return self


class ExtractionConfig(StrictModel):
    concurrency: int = Field(default=1, ge=1)
    max_attempts: int = Field(default=3, ge=1)
    output_token_cap: int = Field(default=16384, ge=256)
    minimum_output_tokens: int = Field(default=4096, ge=256)
    context_safety_margin: int = Field(default=512, ge=0)
    extra_request_body: dict[str, Any] = Field(default_factory=dict)

    @field_validator("extra_request_body")
    @classmethod
    def validate_extra_request_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_extra_body(value)

    @model_validator(mode="after")
    def validate_token_budget(self) -> "ExtractionConfig":
        if self.minimum_output_tokens > self.output_token_cap:
            raise ValueError("minimum_output_tokens cannot exceed output_token_cap")
        return self


class LlmConfig(StrictModel):
    base_url: str = "http://127.0.0.1:30000/v1"
    model: str = "openai/gpt-oss-120b"
    model_revision: str | None = None
    tokenizer: str = "openai/gpt-oss-120b"
    tokenizer_revision: str | None = None
    context_window: int = Field(default=131072, ge=1024)
    connect_timeout_seconds: float = Field(default=10.0, gt=0)
    read_timeout_seconds: float = Field(default=900.0, gt=0)
    temperature: float = Field(default=1.0, ge=0)  # GPT-OSS recommended sampling; > 0 is required for voting
    api_key_env: str = "OPENAI_API_KEY"
    transport_max_attempts: int = Field(default=4, ge=1)
    transport_backoff_base_seconds: float = Field(default=1.0, gt=0)
    transport_backoff_max_seconds: float = Field(default=30.0, gt=0)
    separate_reasoning: bool = True
    extra_request_body: dict[str, Any] = Field(default_factory=dict)
    use_json_schema_response_format: bool = False
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    extraction: ExtractionConfig = Field(default_factory=ExtractionConfig)

    @field_validator("extra_request_body")
    @classmethod
    def validate_extra_request_body(cls, value: dict[str, Any]) -> dict[str, Any]:
        return _validate_extra_body(value)

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_env(cls, value: str) -> str:
        return _validate_env_name(value)

    def request_body_for(self, stage: Literal["classification", "extraction"]) -> dict[str, Any]:
        stage_cfg = self.classification if stage == "classification" else self.extraction
        return {**self.extra_request_body, **stage_cfg.extra_request_body}

    @model_validator(mode="after")
    def validate_context_budget(self) -> "LlmConfig":
        e = self.extraction
        if e.minimum_output_tokens + e.context_safety_margin >= self.context_window:
            raise ValueError("extraction minimum output + safety margin must be below context window")
        c = self.classification
        if c.output_token_cap + c.context_safety_margin >= self.context_window:
            raise ValueError("classification output cap + safety margin must be below context window")
        if c.replicates > 1 and self.temperature <= 0:
            raise ValueError("classification replicates > 1 need llm.temperature > 0: greedy decoding would repeat "
                             "the same answer, so the runs could not vote independently")
        return self


class NcbiConfig(StrictModel):
    base_url: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    tool: str = "gwas_pmc_extractor"
    email_env: str = "NCBI_EMAIL"
    api_key_env: str = "NCBI_API_KEY"
    connect_timeout_seconds: float = Field(default=10.0, gt=0)
    read_timeout_seconds: float = Field(default=120.0, gt=0)
    max_attempts: int = Field(default=6, ge=1)
    backoff_base_seconds: float = Field(default=1.0, gt=0)
    backoff_max_seconds: float = Field(default=60.0, gt=0)
    rate_limit_per_second: Literal["auto"] | float = "auto"
    search_result_limit: int | None = Field(default=30, ge=1)
    search_page_size: int = Field(default=100, ge=1, le=10000)
    concurrency: int = Field(default=8, ge=1)
    refresh_cached_documents: bool = False
    # Articles NCBI permanently refuses (HTTP 4xx from EFetch) or that have no parseable article XML are
    # excluded from extraction with a recorded reason. A larger share than this usually means a systemic
    # problem (invalid API key, policy change), so the stage stops instead.
    max_unavailable_document_fraction: float = Field(default=0.01, ge=0, le=1)

    @field_validator("email_env", "api_key_env")
    @classmethod
    def validate_env_names(cls, value: str) -> str:
        return _validate_env_name(value)

    @field_validator("rate_limit_per_second")
    @classmethod
    def validate_rate_limit(cls, value: Literal["auto"] | float):
        if value != "auto" and float(value) <= 0:
            raise ValueError("rate_limit_per_second must be positive or 'auto'")
        return value

    def resolved_rate_limit(self) -> float:
        if self.rate_limit_per_second != "auto":
            return float(self.rate_limit_per_second)
        return 8.0 if os.getenv(self.api_key_env) else 2.5


CONFIDENCE_RANK = {"low": 1, "medium": 2, "high": 3}


class SnpSetConfig(StrictModel):
    # Output 1 = (GWAS trait, target) labels kept by the classification vote (llm.classification.min_votes),
    # then expert decisions.
    # Expert decisions (CSV). The classification review sheet written by the snp-sets stage can be
    # edited and passed back here unchanged: rows with expert_decision=include|exclude are applied.
    overrides_csv: Path | None = None
    # Output 1 is always complete (it feeds WGS bucketing). Evidence curation (PMC search + LLM extraction)
    # can be limited to the N best-replicated rsIDs per target (ranked by the number of supporting GWAS
    # studies) to keep a PoC run tractable. null = all rsIDs.
    max_rsids_per_target_for_evidence: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _retired_min_confidence(cls, data):
        # 0.3.x `min_confidence`: replaced by the classification vote in 0.4.0. `low` (keep all) is a no-op.
        if isinstance(data, dict) and "min_confidence" in data:
            data = dict(data)
            if data.pop("min_confidence") != "low":
                raise ValueError("snp_sets.min_confidence was removed in 0.4.0: Output 1 now keeps labels proposed by "
                                 "at least llm.classification.min_votes runs; delete the setting")
        return data


class AnnotationConfig(StrictModel):
    # Ensembl/GENCODE GTF (optionally .gz) on the same assembly as the GWAS Catalog (GRCh38).
    # The 2026-02-16 Catalog release is mapped with Ensembl 115: Homo_sapiens.GRCh38.115.gtf.gz.
    gene_gtf: Path | None = None
    flank_bp: int = Field(default=10_000, ge=0)
    # None = all gene biotypes (matches the Catalog's Ensembl mapping); e.g. [protein_coding, lncRNA].
    gene_biotypes: list[str] | None = None
    chromosomes: list[str] = Field(default_factory=lambda: [str(i) for i in range(1, 23)] + ["X", "Y"], min_length=1)
    # BED output naming; most GRCh38 WGS pipelines (GATK/UCSC hg38) use "chr1"...; Ensembl uses "1".
    bed_chrom_prefix: str = "chr"
    # Intergenic rsIDs (Catalog maps them to the nearest upstream/downstream genes):
    #   variant_window        - select a flanking gene's bucket only if it already contains the variant,
    #                           otherwise cover the variant with pos +/- flank_bp (minimal scope; default);
    #   flanking_gene_buckets - always select both flanking genes' buckets (+ a window if still uncovered).
    intergenic_policy: Literal["variant_window", "flanking_gene_buckets"] = "variant_window"


class EvidenceConfig(StrictModel):
    """Which retrieved articles go to LLM extraction. Applied deterministically before `extract`;
    changing it never invalidates finished extractions (tasks are keyed by target, rsID, PMCID).

    Candidates are the hits of '<search_term> AND rsID' whose parsed text mentions the rsID; the caps below
    (and snp_sets.max_rsids_per_target_for_evidence) then limit how many are extracted."""

    # Per (target, rsID) pair, keep at most N eligible articles, newest PMCID first. null = no limit.
    max_articles_per_pair: int | None = Field(default=None, ge=1)
    # Safety net for GPU time: `extract` refuses to start when more tasks are in scope (see `gwas-pmc plan`).
    max_tasks: int | None = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _retired_article_source(cls, data):
        # 0.2.x `article_source`: `target_query` is now the only behaviour; `any` relied on the removed rsID-only search.
        if isinstance(data, dict) and "article_source" in data:
            data = dict(data)
            value = data.pop("article_source")
            if value != "target_query":
                raise ValueError("evidence.article_source was removed in 0.3.0: PMC candidates now come only from "
                                 "'<search_term> AND rsID'; delete the setting")
        return data


class StateConfig(StrictModel):
    work_dir: Path = Path("runs")
    cache_dir: Path = Path("cache")
    stale_running_after_seconds: int = Field(default=0, ge=0)


class ExportConfig(StrictModel):
    allow_partial: bool = False


class WorkflowConfig(StrictModel):
    version: Literal[1] = 1
    input: InputConfig
    gwas: GwasConfig = Field(default_factory=GwasConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    snp_sets: SnpSetConfig = Field(default_factory=SnpSetConfig)
    annotation: AnnotationConfig = Field(default_factory=AnnotationConfig)
    ncbi: NcbiConfig = Field(default_factory=NcbiConfig)
    evidence: EvidenceConfig = Field(default_factory=EvidenceConfig)
    state: StateConfig = Field(default_factory=StateConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)

    def resolved_dict(self, *, base_dir: Path | None = None) -> dict:
        data = self.model_dump(mode="json")
        if base_dir is not None:
            for section, field in PATH_FIELDS:
                if data[section][field] is None:
                    continue
                p = Path(data[section][field])
                if not p.is_absolute():
                    data[section][field] = str((base_dir / p).resolve())
        # Secret values are never represented; only environment variable names exist in config.
        return data

    def fingerprint(self, *, base_dir: Path | None = None) -> str:
        blob = json.dumps(self.resolved_dict(base_dir=base_dir), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


PATH_FIELDS = (
    ("input", "gwas_archive"),
    ("state", "work_dir"),
    ("state", "cache_dir"),
    ("snp_sets", "overrides_csv"),
    ("annotation", "gene_gtf"),
)


def load_config(path: str | Path) -> tuple[WorkflowConfig, Path]:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    config = WorkflowConfig.model_validate(raw)
    base_dir = config_path.parent

    # Resolve paths relative to the config file so execution CWD does not change semantics.
    for section, field in PATH_FIELDS:
        section_obj = getattr(config, section)
        value = getattr(section_obj, field)
        if value is not None and not value.is_absolute():
            setattr(section_obj, field, (base_dir / value).resolve())
    return config, config_path
