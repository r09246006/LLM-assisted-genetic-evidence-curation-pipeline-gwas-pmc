from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from gwas_pmc.config import load_config
from gwas_pmc.workflow import Workflow


def configure_logging(work_dir: Path, verbose: bool = False) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    level = logging.DEBUG if verbose else logging.INFO
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)
    file_handler = logging.FileHandler(work_dir / "workflow.log", encoding="utf-8")
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


STAGES = ("run", "preprocess", "classify", "snp-sets", "annotate", "pmc", "plan", "extract", "filter", "export", "report", "status")


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="gwas-pmc", description="Resumable GWAS-to-PMC evidence extraction workflow")
    p.add_argument("--config", default="config/example.yaml", help="Workflow YAML configuration")
    p.add_argument("--verbose", action="store_true")
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="give terminally failed tasks of the stage(s) being run a fresh attempt budget (history is archived)",
    )
    p.add_argument(
        "--reextract",
        action="store_true",
        help="extract: re-run finished extractions whose inputs changed (otherwise extract stops before any LLM call)",
    )
    sub = p.add_subparsers(dest="command", required=True)
    for name in STAGES:
        sub.add_parser(name)
    lk = sub.add_parser("lookup", help="reference genotype lookup against the exported allele findings")
    lk.add_argument("--topic", required=True)
    lk.add_argument("--variants", nargs="+", required=True, help="e.g. rs7412-CT rs429358-TT")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config, config_path = load_config(args.config)
    if args.command == "lookup":
        from gwas_pmc.lookup import load_findings, match_findings

        path = config.state.work_dir / "artifacts" / "export" / "allele_findings.jsonl"
        result = match_findings(load_findings(path), topic=args.topic, variants=args.variants)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    configure_logging(config.state.work_dir, args.verbose)
    workflow = Workflow(config, config_path, retry_failed=args.retry_failed, reextract=args.reextract)
    try:
        if args.command == "run":
            result = workflow.run_all()
        elif args.command == "preprocess":
            result = workflow.preprocess()
        elif args.command == "classify":
            result = workflow.classify()
        elif args.command == "snp-sets":
            result = workflow.snp_sets()
        elif args.command == "annotate":
            result = workflow.annotate()
        elif args.command == "pmc":
            result = workflow.pmc()
        elif args.command == "plan":
            result = workflow.plan()
        elif args.command == "extract":
            result = workflow.extract()
        elif args.command == "filter":
            result = workflow.filter()
        elif args.command == "export":
            result = workflow.export()
        elif args.command == "report":
            result = workflow.report()
        elif args.command == "status":
            result = workflow.status()
        else:
            raise AssertionError(args.command)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    except Exception as exc:
        logging.getLogger(__name__).exception("workflow command failed: %s", exc)
        workflow.update_manifest(last_error=str(exc))
        print(json.dumps({"error": str(exc), "work_dir": str(config.state.work_dir)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
