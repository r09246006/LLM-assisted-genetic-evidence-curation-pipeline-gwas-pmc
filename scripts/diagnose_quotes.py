"""Re-check the quotes of failed extraction attempts against the article text the model was given.

    python scripts/diagnose_quotes.py runs/three_high

Reads every ``extraction/attempts/**/attempt_NN.error.json`` whose error is the 0.2.1 verbatim-quote check, takes the
model's quote from ``attempt_NN.txt`` and the cached article XML (path from ``state.sqlite``), and classifies the quote
with the 0.2.2 quote check twice: against the text the model saw (the XML parsed with parser v1, as 0.2.1 did) and
against the XML parsed with parser v2. No LLM or network calls; works before or after re-running ``pmc``.
Writes ``artifacts/report/quote_diagnosis.csv`` and prints a summary.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from gwas_pmc.llm.quotes import verify_quote
from gwas_pmc.pmc.parser import PARSER_V1, PARSER_V2, parse_pmc_xml

QUOTE_ERROR = "main_result_quote is not present verbatim"


def task_paths(db: Path, task_type: str) -> dict[str, str]:
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT task_key, output_path FROM tasks WHERE task_type=? AND output_path IS NOT NULL",
                        (task_type,)).fetchall()
    conn.close()
    return dict(rows)


def main(work_dir: str) -> None:
    wd = Path(work_dir)
    art = wd / "artifacts"
    xml = task_paths(wd / "state.sqlite", "pmc_fetch")
    texts: dict[str, tuple[str, str] | None] = {}
    rows = []
    errors = Counter()
    for err_path in sorted((art / "extraction" / "attempts").rglob("attempt_*.error.json")):
        err = json.loads(err_path.read_text(encoding="utf-8"))
        errors[err["error"].split(":")[0][:80]] += 1
        if QUOTE_ERROR not in err["error"]:
            continue
        target_id, rsid, pmcid = err_path.parent.relative_to(art / "extraction" / "attempts").parts
        raw = err_path.with_name(err_path.name.replace(".error.json", ".txt")).read_text(encoding="utf-8")
        try:
            quote = json.loads(raw)["association_assessment"]["main_result_quote"]
        except (ValueError, KeyError, TypeError):
            continue
        row = {"target_id": target_id, "rsid": rsid, "pmcid": pmcid, "attempt": err_path.name.split(".")[0],
               "model_quote": quote, "status_v1_text": "article_missing", "status_v2_text": "article_missing",
               "score_v1": "", "stored_quote_v1": ""}
        if pmcid not in texts:
            path = Path(xml[pmcid]) if pmcid in xml else None
            data = path.read_bytes() if path and path.exists() else None
            texts[pmcid] = (parse_pmc_xml(data, version=PARSER_V1).article_text,
                            parse_pmc_xml(data, version=PARSER_V2).article_text) if data else None
        if texts[pmcid]:
            text_v1, text_v2 = texts[pmcid]
            check = verify_quote(quote, text_v1)
            row.update(status_v1_text=check.status, score_v1=check.score if check.score is not None else "",
                       stored_quote_v1=check.quote or "", status_v2_text=verify_quote(quote, text_v2).status)
        rows.append(row)

    out = art / "report" / "quote_diagnosis.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["model_quote"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    print(f"failed attempts by error: {dict(errors.most_common())}")
    print(f"quote failures re-checked: {len(rows)}")
    for col in ("status_v1_text", "status_v2_text"):
        print(f"  {col}: {dict(Counter(r[col] for r in rows).most_common())}")
    print(f"written: {out}")


if __name__ == "__main__":
    main(sys.argv[1])
