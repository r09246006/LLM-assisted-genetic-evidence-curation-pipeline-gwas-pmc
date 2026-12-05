"""Summarise LLM attempt outcomes from a run ledger (read-only; works on v0.1 ledgers).

Usage: python scripts/pilot_diagnosis.py runs/state.sqlite [task_type]
"""
from __future__ import annotations

import json
import sqlite3
import statistics
import sys
from collections import Counter


def main(db: str, task_type: str = "trait_classification") -> None:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    tasks = Counter(r["state"] for r in conn.execute("SELECT state FROM tasks WHERE task_type=?", (task_type,)))
    attempts = conn.execute(
        "SELECT attempt_no, success, error, request_metadata_json, started_at, ended_at FROM attempts WHERE task_type=?",
        (task_type,),
    ).fetchall()
    errors = Counter(a["error"] for a in attempts if not a["success"])
    completion, input_tokens = [], Counter()
    for a in attempts:
        m = json.loads(a["request_metadata_json"] or "{}")
        u = m.get("response_usage") or {}
        if a["success"] and u.get("completion_tokens"):
            completion.append(int(u["completion_tokens"]))
        if m.get("input_tokens") is not None:
            input_tokens[m["input_tokens"]] += 1
    first_try = sum(1 for a in attempts if a["attempt_no"] == 1 and a["success"])
    starts = [a["started_at"] for a in attempts if a["started_at"]]
    ends = [a["ended_at"] for a in attempts if a["ended_at"]]
    out = {
        "task_type": task_type,
        "tasks": dict(tasks),
        "attempts": len(attempts),
        "first_attempt_success": first_try,
        "failed_attempts_by_error": dict(errors.most_common()),
        "successful_completion_tokens": {
            "n": len(completion),
            "median": statistics.median(completion) if completion else None,
            "p90": sorted(completion)[int(0.9 * len(completion))] if completion else None,
            "max": max(completion) if completion else None,
        },
        "recorded_input_tokens_values": dict(input_tokens.most_common(5)),
        "first_start": min(starts) if starts else None,
        "last_end": max(ends) if ends else None,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
