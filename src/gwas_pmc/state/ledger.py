from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TaskRecord:
    task_type: str
    task_key: str
    input_fingerprint: str
    state: str
    attempts: int
    output_path: str | None
    output_sha256: str | None
    last_error: str | None
    updated_at: str


class TaskLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._init_db()

    def _connection(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.path, timeout=60, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("PRAGMA foreign_keys=ON")
            self._local.conn = conn
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        yield self._connection()

    def _init_db(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_type TEXT NOT NULL,
                    task_key TEXT NOT NULL,
                    input_fingerprint TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN ('pending','running','succeeded','failed')),
                    attempts INTEGER NOT NULL DEFAULT 0,
                    started_at TEXT,
                    updated_at TEXT NOT NULL,
                    output_path TEXT,
                    output_sha256 TEXT,
                    last_error TEXT,
                    PRIMARY KEY(task_type, task_key)
                );

                CREATE TABLE IF NOT EXISTS attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_type TEXT NOT NULL,
                    task_key TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    success INTEGER,
                    prompt_hash TEXT,
                    raw_response_path TEXT,
                    parse_method TEXT,
                    validation_errors_json TEXT,
                    request_metadata_json TEXT,
                    error TEXT,
                    UNIQUE(task_type, task_key, attempt_no)
                );
                CREATE INDEX IF NOT EXISTS idx_tasks_state ON tasks(task_type, state);

                CREATE TABLE IF NOT EXISTS archived_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_type TEXT NOT NULL,
                    task_key TEXT NOT NULL,
                    attempt_no INTEGER NOT NULL,
                    started_at TEXT,
                    ended_at TEXT,
                    success INTEGER,
                    prompt_hash TEXT,
                    raw_response_path TEXT,
                    parse_method TEXT,
                    validation_errors_json TEXT,
                    request_metadata_json TEXT,
                    error TEXT,
                    archived_at TEXT NOT NULL,
                    archive_reason TEXT
                );
                """
            )

    def ensure(self, task_type: str, task_key: str, input_fingerprint: str) -> TaskRecord:
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_type=? AND task_key=?", (task_type, task_key)
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO tasks(task_type,task_key,input_fingerprint,state,updated_at) VALUES(?,?,?,?,?)",
                    (task_type, task_key, input_fingerprint, "pending", now),
                )
            else:
                # Same logical key but changed dependencies, or a finished task whose output file is gone (e.g. moved
                # away by scripts/prune_run.py): invalidate only this task.
                changed = row["input_fingerprint"] != input_fingerprint
                output_lost = (row["state"] == "succeeded" and bool(row["output_path"])
                               and not Path(row["output_path"]).exists())
                if changed or output_lost:
                    conn.execute(
                        """UPDATE tasks SET input_fingerprint=?, state='pending', attempts=0, started_at=NULL,
                           updated_at=?, output_path=NULL, output_sha256=NULL, last_error=NULL
                           WHERE task_type=? AND task_key=?""",
                        (input_fingerprint, now, task_type, task_key),
                    )
                    # Keep the history of the superseded inputs (e.g. an older prompt version) auditable.
                    self._archive_attempts(conn, task_type, task_key, now,
                                           "input fingerprint changed" if changed else "output file missing")
            conn.execute("COMMIT")
        return self.get(task_type, task_key)

    def get(self, task_type: str, task_key: str) -> TaskRecord:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_type=? AND task_key=?", (task_type, task_key)
            ).fetchone()
        if row is None:
            raise KeyError((task_type, task_key))
        return TaskRecord(**{k: row[k] for k in TaskRecord.__dataclass_fields__})

    def last_attempt_metadata(self, task_type: str, task_key: str) -> dict:
        """request_metadata of the most recent attempt (current or archived); {} when there is none."""
        with self.connect() as conn:
            row = conn.execute(
                "SELECT request_metadata_json FROM attempts WHERE task_type=? AND task_key=? ORDER BY attempt_no DESC LIMIT 1",
                (task_type, task_key),
            ).fetchone()
        if row is None or not row["request_metadata_json"]:
            return {}
        return json.loads(row["request_metadata_json"])

    def claim(self, task_type: str, task_key: str) -> TaskRecord | None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM tasks WHERE task_type=? AND task_key=?", (task_type, task_key)
            ).fetchone()
            if row is None or row["state"] == "succeeded" or row["state"] == "running":
                conn.execute("COMMIT")
                return None
            attempt_no = int(row["attempts"]) + 1
            conn.execute(
                """UPDATE tasks SET state='running', attempts=?, started_at=?, updated_at=?, last_error=NULL
                   WHERE task_type=? AND task_key=?""",
                (attempt_no, now, now, task_type, task_key),
            )
            conn.execute(
                "INSERT INTO attempts(task_type,task_key,attempt_no,started_at) VALUES(?,?,?,?)",
                (task_type, task_key, attempt_no, now),
            )
            conn.execute("COMMIT")
        return self.get(task_type, task_key)

    def succeed(
        self,
        task_type: str,
        task_key: str,
        *,
        output_path: str | None = None,
        output_sha256: str | None = None,
        prompt_hash: str | None = None,
        raw_response_path: str | None = None,
        parse_method: str | None = None,
        request_metadata: dict | None = None,
    ) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT attempts FROM tasks WHERE task_type=? AND task_key=?", (task_type, task_key)
            ).fetchone()
            if row is None:
                raise KeyError((task_type, task_key))
            attempt_no = int(row["attempts"])
            conn.execute(
                """UPDATE tasks SET state='succeeded', updated_at=?, output_path=?, output_sha256=?, last_error=NULL
                   WHERE task_type=? AND task_key=?""",
                (now, output_path, output_sha256, task_type, task_key),
            )
            conn.execute(
                """UPDATE attempts SET ended_at=?, success=1, prompt_hash=?, raw_response_path=?,
                   parse_method=?, request_metadata_json=?
                   WHERE task_type=? AND task_key=? AND attempt_no=?""",
                (
                    now,
                    prompt_hash,
                    raw_response_path,
                    parse_method,
                    json.dumps(request_metadata, sort_keys=True) if request_metadata is not None else None,
                    task_type,
                    task_key,
                    attempt_no,
                ),
            )
            conn.execute("COMMIT")

    def fail(
        self,
        task_type: str,
        task_key: str,
        error: str,
        *,
        terminal: bool,
        prompt_hash: str | None = None,
        raw_response_path: str | None = None,
        parse_method: str | None = None,
        validation_errors: list[str] | None = None,
        request_metadata: dict | None = None,
    ) -> None:
        now = utc_now()
        new_state = "failed" if terminal else "pending"
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT attempts FROM tasks WHERE task_type=? AND task_key=?", (task_type, task_key)
            ).fetchone()
            if row is None:
                raise KeyError((task_type, task_key))
            attempt_no = int(row["attempts"])
            conn.execute(
                "UPDATE tasks SET state=?, updated_at=?, last_error=? WHERE task_type=? AND task_key=?",
                (new_state, now, error, task_type, task_key),
            )
            conn.execute(
                """UPDATE attempts SET ended_at=?, success=0, prompt_hash=?, raw_response_path=?,
                   parse_method=?, validation_errors_json=?, request_metadata_json=?, error=?
                   WHERE task_type=? AND task_key=? AND attempt_no=?""",
                (
                    now,
                    prompt_hash,
                    raw_response_path,
                    parse_method,
                    json.dumps(validation_errors or [], sort_keys=True),
                    json.dumps(request_metadata, sort_keys=True) if request_metadata is not None else None,
                    error,
                    task_type,
                    task_key,
                    attempt_no,
                ),
            )
            conn.execute("COMMIT")


    def reset(self, task_type: str, task_key: str, *, reason: str = "manually reset") -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """UPDATE tasks SET state='pending', attempts=0, started_at=NULL, updated_at=?,
                   output_path=NULL, output_sha256=NULL, last_error=? WHERE task_type=? AND task_key=?""",
                (now, reason, task_type, task_key),
            )
            conn.execute("DELETE FROM attempts WHERE task_type=? AND task_key=?", (task_type, task_key))

    @staticmethod
    def _archive_attempts(conn: sqlite3.Connection, task_type: str, task_key: str, now: str, reason: str) -> int:
        """Move a task's attempt rows to ``archived_attempts`` and rename their raw/error files.

        Raw-response files get an ``.archived-<timestamp>`` suffix so new attempts (which restart at 1) never
        overwrite the evidence of earlier ones.
        """
        stamp = now.replace(":", "").replace("-", "").split(".")[0]
        rows = conn.execute("SELECT * FROM attempts WHERE task_type=? AND task_key=?", (task_type, task_key)).fetchall()
        for row in rows:
            raw = row["raw_response_path"]
            archived_raw = raw
            if raw:
                for src in (Path(raw), Path(raw).with_suffix(".error.json")):
                    if src.exists():
                        dst = src.with_name(f"{src.name}.archived-{stamp}")
                        src.replace(dst)
                        if src == Path(raw):
                            archived_raw = str(dst)
            conn.execute(
                """INSERT INTO archived_attempts(task_type,task_key,attempt_no,started_at,ended_at,success,
                   prompt_hash,raw_response_path,parse_method,validation_errors_json,request_metadata_json,error,
                   archived_at,archive_reason)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (row["task_type"], row["task_key"], row["attempt_no"], row["started_at"], row["ended_at"],
                 row["success"], row["prompt_hash"], archived_raw, row["parse_method"],
                 row["validation_errors_json"], row["request_metadata_json"], row["error"], now, reason),
            )
        conn.execute("DELETE FROM attempts WHERE task_type=? AND task_key=?", (task_type, task_key))
        return len(rows)

    def reset_failed(self, task_type: str) -> int:
        """Return terminally failed tasks of one type to pending with a fresh attempt budget.

        Previous attempts are archived (see ``_archive_attempts``) so the failure history stays auditable.
        """
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            keys = [r["task_key"] for r in conn.execute(
                "SELECT task_key FROM tasks WHERE task_type=? AND state='failed'", (task_type,)
            ).fetchall()]
            for key in keys:
                self._archive_attempts(conn, task_type, key, now, "reset by --retry-failed")
                conn.execute(
                    """UPDATE tasks SET state='pending', attempts=0, started_at=NULL, updated_at=?,
                       last_error='reset by --retry-failed' WHERE task_type=? AND task_key=?""",
                    (now, task_type, key),
                )
            conn.execute("COMMIT")
            return len(keys)

    def reset_stale_running(self, stale_after_seconds: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)).isoformat()
        now = utc_now()
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            stale = conn.execute(
                "SELECT task_type,task_key,attempts FROM tasks WHERE state='running' AND started_at < ?",
                (cutoff,),
            ).fetchall()
            for row in stale:
                conn.execute(
                    """UPDATE attempts SET ended_at=?, success=0, error='interrupted; reclaimed on workflow start'
                       WHERE task_type=? AND task_key=? AND attempt_no=? AND ended_at IS NULL""",
                    (now, row["task_type"], row["task_key"], row["attempts"]),
                )
            cur = conn.execute(
                """UPDATE tasks SET state='pending', updated_at=?, last_error='reclaimed stale running task'
                   WHERE state='running' AND started_at < ?""",
                (now, cutoff),
            )
            conn.execute("COMMIT")
            return cur.rowcount

    def rows(self, task_type: str | None = None, state: str | None = None) -> list[dict]:
        sql = "SELECT * FROM tasks WHERE 1=1"
        params: list[str] = []
        if task_type is not None:
            sql += " AND task_type=?"
            params.append(task_type)
        if state is not None:
            sql += " AND state=?"
            params.append(state)
        sql += " ORDER BY task_type, task_key"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def summary(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT task_type,state,COUNT(*) AS n FROM tasks GROUP BY task_type,state ORDER BY task_type,state"
            ).fetchall()
        for row in rows:
            out.setdefault(row["task_type"], {})[row["state"]] = int(row["n"])
        return out
