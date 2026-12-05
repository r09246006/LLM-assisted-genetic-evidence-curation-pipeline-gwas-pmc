from gwas_pmc.state import TaskLedger


def test_fingerprint_change_invalidates_only_same_task(tmp_path):
    ledger = TaskLedger(tmp_path / "state.sqlite")
    ledger.ensure("x", "a", "one")
    ledger.claim("x", "a")
    ledger.succeed("x", "a", output_path="out", output_sha256="abc")
    ledger.ensure("x", "b", "same")
    ledger.claim("x", "b")
    ledger.succeed("x", "b")

    changed = ledger.ensure("x", "a", "two")
    assert changed.state == "pending"
    assert changed.attempts == 0
    assert ledger.get("x", "b").state == "succeeded"


def test_reclaim_running_marks_attempt_interrupted(tmp_path):
    ledger = TaskLedger(tmp_path / "state.sqlite")
    ledger.ensure("x", "a", "one")
    ledger.claim("x", "a")
    assert ledger.reset_stale_running(0) == 1
    assert ledger.get("x", "a").state == "pending"
    with ledger.connect() as conn:
        attempt = conn.execute("SELECT success,error FROM attempts WHERE task_type='x' AND task_key='a'").fetchone()
    assert attempt["success"] == 0
    assert "interrupted" in attempt["error"]
