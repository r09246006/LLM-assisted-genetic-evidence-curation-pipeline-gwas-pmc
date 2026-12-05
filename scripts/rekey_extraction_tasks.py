"""One-off upgrade from 0.3.0: keep finished extractions after the fingerprint stopped including budget settings.

Up to 0.3.0 an extraction task's fingerprint included the request-budget settings (context_window, output_token_cap,
minimum_output_tokens, context_safety_margin), so changing any of them re-ran every finished extraction. From 0.3.1
they are not part of the fingerprint, which by itself would change every stored fingerprint once more.

For each succeeded extraction task in the current scope, this script recomputes the old-format fingerprint with the
budget values you ran with. Only on an exact match (so article text, prompt, schema, model and sampling settings are
all unchanged) is the stored fingerprint replaced by the new one. Nothing else is touched; no LLM or network calls.

    python scripts/rekey_extraction_tasks.py --config config/three_high.yaml \\
        --output-token-cap 32768 60000 --minimum-output-tokens 8192 256            # dry run: counts only
    python scripts/rekey_extraction_tasks.py ... --apply                         # write the new fingerprints

Every value list defaults to the current config value; all combinations of the given values are tried.
Run it while no other `gwas-pmc` command is running on the same work directory.
"""
from __future__ import annotations

import argparse
import itertools
from collections import Counter
from pathlib import Path

from gwas_pmc.config import load_config
from gwas_pmc.extraction.runner import (
    TASK_TYPE,
    _load_article,
    extraction_fingerprint_basis,
    iter_study_pairs,
    legacy_extraction_fingerprint,
    task_key,
)
from gwas_pmc.state import TaskLedger
from gwas_pmc.util import fingerprint


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--context-window", type=int, nargs="+")
    ap.add_argument("--output-token-cap", type=int, nargs="+")
    ap.add_argument("--minimum-output-tokens", type=int, nargs="+")
    ap.add_argument("--context-safety-margin", type=int, nargs="+")
    ap.add_argument("--apply", action="store_true", help="write the new fingerprints (default: dry run)")
    args = ap.parse_args(argv)

    config, _ = load_config(args.config)
    e = config.llm.extraction
    combos = list(itertools.product(
        args.context_window or [config.llm.context_window],
        args.output_token_cap or [e.output_token_cap],
        args.minimum_output_tokens or [e.minimum_output_tokens],
        args.context_safety_margin or [e.context_safety_margin],
    ))
    work_dir = config.state.work_dir
    pairs_path = work_dir / "artifacts" / "extraction" / "study_pairs.parquet"
    if not pairs_path.exists():
        raise SystemExit(f"{pairs_path} is missing; run `gwas-pmc extract` once to write the extraction scope")
    lock = (work_dir / ".workflow.lock").open("a+")
    try:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise SystemExit(f"another gwas-pmc command is using {work_dir}; stop it first") from exc
    except ImportError:
        pass
    ledger = TaskLedger(work_dir / "state.sqlite")

    counts: Counter = Counter()
    matched_by: Counter = Counter()
    updates: list[tuple[str, str, str]] = []
    unmatched: list[str] = []
    cached = None
    for pair in sorted(iter_study_pairs(pairs_path), key=lambda p: p["pmcid"]):
        key = task_key(pair)
        try:
            rec = ledger.get(TASK_TYPE, key)
        except KeyError:
            counts["not_started"] += 1
            continue
        if rec.state != "succeeded" or not rec.output_path or not Path(rec.output_path).exists():
            counts[f"not_succeeded ({rec.state})"] += 1
            continue
        if cached is None or cached[0] != pair["pmcid"]:
            article, article_hash = _load_article(ledger, pair["pmcid"])
            cached = (pair["pmcid"], article, article_hash)
        basis = extraction_fingerprint_basis(config, pair, cached[2], cached[1]["article_text"])
        new = fingerprint(basis)
        if rec.input_fingerprint == new:
            counts["already_current"] += 1
            continue
        for cw, cap, mn, mg in combos:
            old = legacy_extraction_fingerprint(basis, context_window=cw, output_token_cap=cap,
                                                minimum_output_tokens=mn, context_safety_margin=mg)
            if old == rec.input_fingerprint:
                updates.append((key, old, new))
                matched_by[f"context_window={cw} output_token_cap={cap} minimum_output_tokens={mn} "
                           f"context_safety_margin={mg}"] += 1
                break
        else:
            unmatched.append(key)

    print(f"succeeded tasks to rekey: {len(updates):,}")
    for label, n in matched_by.most_common():
        print(f"  {n:,}  {label}")
    print(f"succeeded tasks whose other inputs changed (left as they are, will re-run): {len(unmatched):,}"
          + (f", e.g. {unmatched[0]}" if unmatched else ""))
    for label, n in sorted(counts.items()):
        print(f"{label}: {n:,}")
    if not args.apply:
        print("dry run: nothing written (add --apply)")
        return
    with ledger.connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        changed = 0
        for key, old, new in updates:
            changed += conn.execute(
                "UPDATE tasks SET input_fingerprint=? WHERE task_type=? AND task_key=? AND input_fingerprint=? "
                "AND state='succeeded'", (new, TASK_TYPE, key, old)).rowcount
        conn.execute("COMMIT")
    print(f"rekeyed {changed:,} tasks")


if __name__ == "__main__":
    main()
