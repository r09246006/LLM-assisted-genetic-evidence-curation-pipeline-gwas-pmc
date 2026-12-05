from __future__ import annotations

import json
import logging
from pathlib import Path

from gwas_pmc.annotation import run_annotation
from gwas_pmc.classification import run_trait_classification
from gwas_pmc.config import WorkflowConfig
from gwas_pmc.export import export_results
from gwas_pmc.extraction import run_deterministic_filter, run_study_extraction
from gwas_pmc.extraction.runner import finished_tasks_with_changed_inputs
from gwas_pmc.extraction.scope import plan_scopes, render_plan, select_study_pairs
from gwas_pmc.pmc.mentions import write_rsid_mentions
from gwas_pmc.gwas import preprocess_gwas
from gwas_pmc.gwas.preprocess import STAGE_VERSION
from gwas_pmc.llm import SGLangClient
from gwas_pmc.pmc.client import NcbiClient
from gwas_pmc.pmc.runner import fetch_and_parse_documents, run_pmc_searches
from gwas_pmc.provenance import build_manifest, utc_now, write_failure_summary, write_manifest
from gwas_pmc.quality import current_task_keys
from gwas_pmc.report import write_report
from gwas_pmc.snp_sets import build_snp_sets
from gwas_pmc.state import ArtifactStore, TaskLedger
from gwas_pmc.util import fingerprint, sha256_file

log = logging.getLogger(__name__)


class Workflow:
    def __init__(
        self,
        config: WorkflowConfig,
        config_path: Path,
        *,
        project_root: Path | None = None,
        retry_failed: bool = False,
        reextract: bool = False,
    ):
        self.config = config
        self.retry_failed = retry_failed
        self.reextract = reextract
        self.config_path = config_path
        self.project_root = project_root or Path(__file__).resolve().parents[2]
        self.work_dir = config.state.work_dir
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock_handle = (self.work_dir / ".workflow.lock").open("a+")
        try:
            import fcntl
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:
            log.warning("fcntl is unavailable; concurrent coordinators cannot be prevented on this platform")
        except BlockingIOError as exc:
            raise RuntimeError(f"another workflow coordinator is already using {self.work_dir}") from exc
        self.artifacts = ArtifactStore(self.work_dir / "artifacts")
        self.ledger = TaskLedger(self.work_dir / "state.sqlite")
        reclaimed = self.ledger.reset_stale_running(config.state.stale_running_after_seconds)
        if reclaimed:
            log.warning("reclaimed %d stale running tasks", reclaimed)
        self.manifest_path = self.work_dir / "run_manifest.json"
        self.failure_path = self.work_dir / "failure_summary.json"
        self._manifest_extra: dict = {"started_at": utc_now(), "stages": {}}
        self.update_manifest()

    def update_manifest(self, **extra) -> None:
        self._manifest_extra.update(extra)
        manifest = build_manifest(
            self.config, config_path=self.config_path, ledger=self.ledger, project_root=self.project_root
        )
        manifest.update(self._manifest_extra)
        write_manifest(self.manifest_path, manifest)
        write_failure_summary(self.failure_path, self.ledger, current_task_keys(self.artifacts.root))

    def _record_stage(self, name: str, result: dict) -> dict:
        self._manifest_extra.setdefault("stages", {})[name] = result
        self.update_manifest()
        log.info("stage %s complete: %s", name, result)
        return result

    @property
    def gwas_dir(self) -> Path:
        return self.artifacts.path("gwas")

    def preprocess(self) -> dict:
        task_type, task_key = "gwas_preprocess", "catalog"
        input_hash = sha256_file(self.config.input.gwas_archive)
        fp = fingerprint({
            "stage_version": STAGE_VERSION,
            "archive_sha256": input_hash,
            "gwas_config": self.config.gwas.model_dump(mode="json"),
        })
        rec = self.ledger.ensure(task_type, task_key, fp)
        required = [
            self.gwas_dir / "associations.parquet",
            self.gwas_dir / "rsid_summary.parquet",
            self.gwas_dir / "traits.parquet",
            self.gwas_dir / "exclusions.parquet",
            self.gwas_dir / "stats.json",
        ]
        if rec.state == "succeeded" and all(p.exists() for p in required):
            summary = json.loads((self.gwas_dir / "stats.json").read_text(encoding="utf-8"))
            return self._record_stage("preprocess", summary)
        if rec.state == "succeeded":
            self.ledger.reset(task_type, task_key, reason="preprocess output artifact missing")
        claim = self.ledger.claim(task_type, task_key)
        if claim is None:
            raise RuntimeError("GWAS preprocessing task could not be claimed")
        try:
            summary = preprocess_gwas(self.config.input.gwas_archive, self.config.gwas, self.gwas_dir)
            stats_path = self.gwas_dir / "stats.json"
            self.ledger.succeed(
                task_type, task_key, output_path=str(stats_path), output_sha256=sha256_file(stats_path),
                request_metadata={"archive_sha256": input_hash, "parameters": self.config.gwas.model_dump(mode="json")},
            )
            return self._record_stage("preprocess", summary)
        except Exception as exc:
            self.ledger.fail(task_type, task_key, str(exc), terminal=True)
            self.update_manifest(last_error=str(exc))
            raise

    def llm_preflight(self, client: SGLangClient | None = None) -> tuple[SGLangClient, dict]:
        client = client or SGLangClient(self.config.llm)
        info = client.preflight()
        self._manifest_extra["llm_service"] = info
        self.update_manifest()
        return client, info

    def classify(self, client: SGLangClient | None = None) -> dict:
        traits = self.gwas_dir / "traits.parquet"
        if not traits.exists():
            raise RuntimeError("GWAS preprocessing artifacts are missing; run preprocess first")
        client, _ = self.llm_preflight(client)
        result = run_trait_classification(
            config=self.config, traits_path=traits, ledger=self.ledger, artifacts=self.artifacts, client=client,
            retry_failed=self.retry_failed,
        )
        try:
            self._manifest_extra["tokenizer"] = client.tokenizer_metadata()
        except Exception as exc:
            self._manifest_extra["tokenizer"] = {"error": str(exc)}
        self._record_stage("classification", result)
        if result["failed"]:
            raise RuntimeError(f"trait classification has {result['failed']} failed batches")
        return result

    def snp_sets(self) -> dict:
        assoc = self.gwas_dir / "associations.parquet"
        classes = self.artifacts.path("classification/results.parquet")
        if not assoc.exists() or not classes.exists():
            raise RuntimeError("GWAS associations and successful classification results are required")
        result = build_snp_sets(
            config=self.config, associations_path=assoc, classification_path=classes, artifacts=self.artifacts
        )
        return self._record_stage("snp_sets", result)

    def annotate(self) -> dict:
        snp_sets_path = self.artifacts.path("snp_sets/snp_sets.parquet")
        assoc = self.gwas_dir / "associations.parquet"
        if not snp_sets_path.exists():
            raise RuntimeError("SNP-set artifact is missing; run snp-sets first")
        summary = run_annotation(
            config=self.config, snp_sets_path=snp_sets_path, associations_path=assoc, artifacts=self.artifacts
        )
        compact = {
            "gene_intervals_available": summary["gene_intervals_available"],
            "union": summary["union"],
            "per_target": {k: {"rsids": v["rsids"], "gene_buckets": v["gene_buckets"], "selected_bp": v["selected_bp"]}
                           for k, v in summary["per_target"].items()},
        }
        return self._record_stage("annotation", compact)

    def report(self) -> dict:
        report = write_report(work_dir=self.work_dir, ledger=self.ledger, artifacts=self.artifacts)
        log.info("run report written to %s", self.artifacts.path("report/metrics.md"))
        return report

    def pmc(self, client: NcbiClient | None = None) -> dict:
        snp_sets_path = self.artifacts.path("snp_sets/snp_sets.parquet")
        if not snp_sets_path.exists():
            raise RuntimeError("SNP-set artifact is missing; run snp-sets first")
        client = client or NcbiClient(self.config.ncbi)
        searches = run_pmc_searches(
            config=self.config, snp_sets_path=snp_sets_path, ledger=self.ledger, artifacts=self.artifacts, client=client,
            retry_failed=self.retry_failed,
        )
        result = {"searches": searches}
        if searches["failed"]:
            self._record_stage("pmc", result)
            raise RuntimeError(f"PMC search has {searches['failed']} failed tasks")
        docs = fetch_and_parse_documents(
            config=self.config,
            pairs_path=searches["pairs_path"],
            ledger=self.ledger,
            cache_dir=self.config.state.cache_dir,
            client=client,
            retry_failed=self.retry_failed,
        )
        unavailable = docs.pop("unavailable_documents")
        failed_docs = docs.pop("failed_documents")
        self.artifacts.write_json("pmc/unavailable_documents.json", {
            "note": "Permanently unavailable from NCBI EFetch (HTTP 4xx) or without parseable article XML; "
                    "excluded from extraction. Re-check later with --retry-failed pmc.",
            "documents": unavailable,
        })
        result["documents"] = docs
        self._record_stage("pmc", result)
        if docs["failed"]:
            examples = ", ".join(f"{d['pmcid']} ({d['error'][:80]})" for d in failed_docs[:3])
            raise RuntimeError(
                f"PMC retrieval/parsing has {docs['failed']} failed documents after retries (transient errors, e.g. "
                f"{examples}); re-run with --retry-failed pmc"
            )
        share = docs["unavailable"] / docs["documents"] if docs["documents"] else 0.0
        if share > self.config.ncbi.max_unavailable_document_fraction:
            raise RuntimeError(
                f"{docs['unavailable']} of {docs['documents']} PMC documents ({share:.1%}) are unavailable, above "
                f"ncbi.max_unavailable_document_fraction={self.config.ncbi.max_unavailable_document_fraction}; this "
                "usually means a systemic problem (API key, NCBI policy). See pmc/unavailable_documents.json"
            )
        if docs["unavailable"]:
            log.warning("%d PMC documents are unavailable and will be excluded from extraction (pmc/unavailable_documents.json)",
                        docs["unavailable"])
        # Task filter input: does the parsed text (what extraction will read) mention the rsID?
        result["rsid_mentions"] = write_rsid_mentions(pairs_path=searches["pairs_path"], ledger=self.ledger,
                                                      artifacts=self.artifacts)
        log.info("rsID mention check: %d of %d (rsID, article) pairs mention the rsID in the parsed text",
                 result["rsid_mentions"]["mentioning_rsid"], result["rsid_mentions"]["rsid_article_pairs_checked"])
        self._record_stage("pmc", result)
        return result

    @property
    def study_pairs_path(self) -> Path:
        return self.artifacts.path("extraction/study_pairs.parquet")

    def plan(self) -> dict:
        pairs = self.artifacts.path("pmc/pairs.parquet")
        if not pairs.exists():
            raise RuntimeError("PMC pair artifact is missing; run pmc first")
        from gwas_pmc.report import task_stats

        stats = task_stats(self.ledger, "study_extraction") or {}
        plan = plan_scopes(pairs_path=pairs, snp_sets_path=self.artifacts.path("snp_sets/snp_sets.parquet"),
                           ledger=self.ledger, artifacts=self.artifacts, tasks_per_hour=stats.get("succeeded_per_hour"),
                           max_rsids_searched=self.config.snp_sets.max_rsids_per_target_for_evidence)
        self.artifacts.write_json("report/extraction_plan.json", plan)
        md = render_plan(plan)
        self.artifacts.write_text("report/extraction_plan.md", md)
        log.info("extraction plan written to %s\n%s", self.artifacts.path("report/extraction_plan.md"), md)
        return plan

    def extract(self, client: SGLangClient | None = None) -> dict:
        pairs = self.artifacts.path("pmc/pairs.parquet")
        if not pairs.exists():
            raise RuntimeError("PMC pair artifact is missing; run pmc first")
        study_pairs, scope = select_study_pairs(
            config=self.config, pairs_path=pairs, snp_sets_path=self.artifacts.path("snp_sets/snp_sets.parquet"),
            ledger=self.ledger, artifacts=self.artifacts,
        )
        log.info("extraction scope: %d of %d candidate tasks (excluded: %s)",
                 scope["tasks_in_scope"], scope["candidate_tasks"], scope["excluded"])
        cap = self.config.evidence.max_tasks
        if cap is not None and scope["tasks_in_scope"] > cap:
            self._record_stage("extraction", {"scope": scope, "refused": True})
            raise RuntimeError(
                f"{scope['tasks_in_scope']:,} extraction tasks are in scope, above evidence.max_tasks={cap:,}. "
                "Run `gwas-pmc plan` to compare scope settings, then narrow the scope or raise the limit"
            )
        if not self.reextract:
            # Stop before any LLM call if finished work would be thrown away (e.g. a prompt, model or sampling change).
            changed = finished_tasks_with_changed_inputs(config=self.config, pairs_path=study_pairs, ledger=self.ledger)
            if changed:
                self._record_stage("extraction", {"scope": scope, "refused": True, "finished_tasks_with_changed_inputs": len(changed)})
                raise RuntimeError(
                    f"{len(changed):,} finished extractions in scope would be re-run because their inputs changed "
                    f"(article text, prompt/schema, model or sampling settings; e.g. {changed[0]}). Restore the previous "
                    "settings, or pass --reextract to re-run them. After upgrading from 0.3.0, run "
                    "scripts/rekey_extraction_tasks.py first"
                )
        client, _ = self.llm_preflight(client)
        result = run_study_extraction(
            config=self.config, pairs_path=study_pairs, ledger=self.ledger, artifacts=self.artifacts, client=client,
            retry_failed=self.retry_failed,
        )
        result["scope"] = scope
        try:
            self._manifest_extra["tokenizer"] = client.tokenizer_metadata()
        except Exception as exc:
            self._manifest_extra["tokenizer"] = {"error": str(exc)}
        self._record_stage("extraction", result)
        if result["failed"] and not self.config.export.allow_partial:
            raise RuntimeError(f"study extraction has {result['failed']} failed tasks; final export is blocked")
        return result

    def filter(self) -> dict:
        if not self.study_pairs_path.exists():
            raise RuntimeError("extraction scope is missing; run extract first")
        result = run_deterministic_filter(pairs_path=self.study_pairs_path, ledger=self.ledger, artifacts=self.artifacts)
        return self._record_stage("filter", result)

    def export(self) -> dict:
        # Recompute the deterministic filter so export never combines a stale decision file with newer extractions.
        self.filter()
        result = export_results(
            config=self.config,
            snp_sets_path=self.artifacts.path("snp_sets/snp_sets.parquet"),
            pairs_path=self.study_pairs_path,
            filter_path=self.artifacts.path("filter/decisions.parquet"),
            ledger=self.ledger,
            artifacts=self.artifacts,
        )
        return self._record_stage("export", result)

    def run_all(self, *, llm_client: SGLangClient | None = None, ncbi_client: NcbiClient | None = None) -> dict:
        results: dict[str, dict] = {}
        for label, path in (("annotation.gene_gtf", self.config.annotation.gene_gtf),
                            ("snp_sets.overrides_csv", self.config.snp_sets.overrides_csv)):
            if path is not None and not Path(path).exists():
                raise FileNotFoundError(f"{label} does not exist: {path} (checked before any LLM work starts)")
        try:
            results["preprocess"] = self.preprocess()
            llm = llm_client or SGLangClient(self.config.llm)
            results["classification"] = self.classify(llm)
            results["snp_sets"] = self.snp_sets()
            results["annotation"] = self.annotate()
            results["pmc"] = self.pmc(ncbi_client or NcbiClient(self.config.ncbi))
            results["extraction"] = self.extract(llm)
            results["filter"] = self.filter()
            results["export"] = self.export()
            self.update_manifest(completed_at=utc_now(), status="succeeded")
            return results
        except Exception as exc:
            self.update_manifest(completed_at=utc_now(), status="failed", last_error=str(exc))
            raise
        finally:
            # The report is useful for partial runs too (e.g. Output 1 numbers before extraction finishes).
            try:
                self.report()
            except Exception as exc:  # never mask the original failure
                log.warning("run report could not be written: %s", exc)

    def status(self) -> dict:
        result = {"work_dir": str(self.work_dir), "task_summary": self.ledger.summary(), "failures": self.ledger.rows(state="failed")}
        return result
