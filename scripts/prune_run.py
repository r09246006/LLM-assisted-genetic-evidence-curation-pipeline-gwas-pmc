"""Move files that the current outputs do not use out of a run directory and the PMC cache. Nothing is deleted.

    python scripts/prune_run.py --config config/three_high.yaml            # dry run: what would move, and why
    python scripts/prune_run.py --config config/three_high.yaml --apply    # move

"Current" is read from the run's own artifacts, the same way the report scopes its statistics:

  classification  batches of every run in classification/batch_plan.json
  PMC searches    pairs in pmc/search_summary.parquet
  PMC documents   PMCIDs in pmc/pairs.parquet, parsed with the current parser version
  extraction      tasks in extraction/study_pairs.parquet

Everything else under those trees moves: tasks from earlier scopes, rsID-only searches (removed in 0.3.0), parsed
articles from older parser versions, attempt files archived after an input change (``*.archived-*``), and files left
at the artifacts root (e.g. a zip of the artifacts). Files keep their relative paths under
``<work_dir>.superseded/`` and ``<cache_dir>.superseded/``; ``moved_files.tsv`` there lists each file and the reason.
The ledger keeps its full history; a moved output that is needed again is recomputed on the next run.
Run it while no other gwas-pmc command uses the work directory, then run `gwas-pmc plan` and `gwas-pmc report`.
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from gwas_pmc.config import load_config
from gwas_pmc.pmc.parser import PARSER_VERSION
from gwas_pmc.quality import current_task_keys


def plan_moves(work_dir: Path, cache_dir: Path) -> list[tuple[Path, str, str]]:
    """(source, "run" | "cache", reason) for every file or directory to move."""
    art = work_dir / "artifacts"
    keys = current_task_keys(art)
    missing = [k for k in ("trait_classification", "pmc_search_pair", "pmc_fetch", "study_extraction") if keys[k] is None]
    if missing:
        raise SystemExit(f"cannot tell which files are current: missing artifacts for {missing}; finish the run first")
    moves: list[tuple[Path, str, str]] = []
    run_dest, cache_dest = "run", "cache"

    for f in sorted(art.iterdir()):
        if f.is_file():
            moves.append((f, run_dest, "not a workflow artifact"))

    classification = keys["trait_classification"]
    for sub in ("batches", "attempts"):
        for p in sorted((art / "classification" / sub).glob("*")):
            if p.name.removesuffix(".json") not in classification:
                moves.append((p, run_dest, "classification batch not in the current batch plan"))

    if (art / "pmc" / "search" / "rsid").exists():
        moves.append((art / "pmc" / "search" / "rsid", run_dest, "rsID-only search (removed in 0.3.0)"))
    for p in sorted((art / "pmc" / "search" / "pairs").glob("*/*.json")):
        if f"{p.parent.name}:{p.stem}" not in keys["pmc_search_pair"]:
            moves.append((p, run_dest, "search for a pair not in the current PMC scope"))

    extraction = keys["study_extraction"]
    for p in sorted((art / "extraction" / "raw").glob("*/*/*.json")):
        if f"{p.parent.parent.name}:{p.parent.name}:{p.stem}" not in extraction:
            moves.append((p, run_dest, "extraction outside the current scope"))
    for p in sorted((art / "extraction" / "attempts").glob("*/*/*")):
        if p.is_dir() and f"{p.parent.parent.name}:{p.parent.name}:{p.name}" not in extraction:
            moves.append((p, run_dest, "extraction attempts outside the current scope"))

    moved_dirs = {m[0] for m in moves if m[0].is_dir()}
    for p in sorted(art.rglob("*.archived-*")):
        if not any(d in p.parents for d in moved_dirs):
            moves.append((p, run_dest, "attempt archived after an input change"))

    docs = keys["pmc_fetch"]
    for p in sorted((cache_dir / "pmc" / "parsed").glob("*.json")):
        pmcid, _, version = p.stem.partition(".")
        if version != PARSER_VERSION:
            moves.append((p, cache_dest, f"parsed with an older parser ({version})"))
        elif pmcid not in docs:
            moves.append((p, cache_dest, "article not in the current PMC scope"))
    for p in sorted((cache_dir / "pmc" / "xml").glob("*")):
        if p.name.split(".")[0] not in docs:
            moves.append((p, cache_dest, "article not in the current PMC scope"))
    return moves


def _count_files(p: Path) -> int:
    return sum(1 for f in p.rglob("*") if f.is_file()) if p.is_dir() else 1


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--apply", action="store_true", help="move the files (default: dry run)")
    args = ap.parse_args(argv)
    config, _ = load_config(args.config)
    work_dir, cache_dir = config.state.work_dir, config.state.cache_dir

    lock = (work_dir / ".workflow.lock").open("a+")
    try:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(f"another gwas-pmc command is using {work_dir}; stop it first") from exc
    except ImportError:
        pass

    moves = plan_moves(work_dir, cache_dir)
    by_reason: Counter = Counter()
    for src, where, reason in moves:
        by_reason[(where, reason)] += _count_files(src)
    for (where, reason), n in sorted(by_reason.items()):
        print(f"{where:5}  {n:>8,}  {reason}")
    print(f"total: {sum(by_reason.values()):,} files")
    if not args.apply:
        print("dry run: nothing moved (add --apply)")
        return

    roots = {"run": (work_dir, work_dir.parent / f"{work_dir.name}.superseded"),
             "cache": (cache_dir, cache_dir.parent / f"{cache_dir.name}.superseded")}
    logs: dict[Path, list[tuple[str, str]]] = {}
    for src, where, reason in moves:
        base, dest_root = roots[where]
        rel = src.relative_to(base)
        dst = dest_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SystemExit(f"{dst} already exists; move it away first")
        shutil.move(str(src), str(dst))
        logs.setdefault(dest_root, []).append((str(rel), reason))
    for root in (work_dir / "artifacts", cache_dir / "pmc"):
        for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: len(p.parts), reverse=True):
            if not any(d.iterdir()):
                d.rmdir()
    for dest_root, rows in logs.items():
        path = dest_root / "moved_files.tsv"
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh, delimiter="\t")
            if new:
                w.writerow(["path", "reason"])
            w.writerows(rows)
        print(f"moved {len(rows):,} entries to {dest_root} (see moved_files.tsv)")


if __name__ == "__main__":
    main()
