"""A finished run can be pruned to the files its current outputs use, and still re-runs cleanly afterwards."""
import gc
import importlib.util
import json
from pathlib import Path

from helpers import FakeNcbi, FakeSGLang
from test_end_to_end import make_config

from gwas_pmc.state import TaskLedger
from gwas_pmc.workflow import Workflow

ROOT = Path(__file__).resolve().parents[2]


def load_prune():
    spec = importlib.util.spec_from_file_location("prune_run", ROOT / "scripts/prune_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_prune_moves_only_superseded_files(tmp_path, capsys):
    config, path = make_config(tmp_path)
    Workflow(config, path).run_all(llm_client=FakeSGLang(config.llm), ncbi_client=FakeNcbi())
    gc.collect()
    wd, cache, art = config.state.work_dir, config.state.cache_dir, config.state.work_dir / "artifacts"
    # Leftovers like those in the three-highs work dir.
    clutter = [
        art / "artifacts.zip",
        art / "pmc/search/rsid/rs100.json",
        art / "extraction/raw/T0001/rs999/PMC1.json",
        art / "extraction/attempts/T0001/rs999/PMC1/attempt_01.txt",
        next((art / "extraction/attempts").glob("*/*/*")) / "attempt_01.txt.archived-20261107T000000",
        cache / "pmc/parsed/PMC1001.jats-evidence-v1.json",
        cache / "pmc/xml/PMC9999.xml",
    ]
    for f in clutter:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("{}")
    current = sorted(p for p in art.rglob("*") if p.is_file() and p not in clutter)

    prune = load_prune()
    prune.main(["--config", str(path)])
    assert "dry run" in capsys.readouterr().out and all(f.exists() for f in clutter)
    prune.main(["--config", str(path), "--apply"])
    assert not any(f.exists() for f in clutter)
    assert all(f.exists() for f in current)                       # nothing the current outputs use was moved
    assert (wd.parent / f"{wd.name}.superseded/artifacts/artifacts.zip").exists()
    assert (cache.parent / f"{cache.name}.superseded/pmc/parsed/PMC1001.jats-evidence-v1.json").exists()
    moved = (wd.parent / f"{wd.name}.superseded/moved_files.tsv").read_text()
    assert "rsID-only search" in moved and "outside the current scope" in moved and "archived after an input change" in moved
    assert list((cache / "pmc/parsed").glob("*.jats-evidence-v1.json")) == []

    # The pruned run still re-runs every stage without new LLM or NCBI work, and the report is consistent.
    llm, ncbi = FakeSGLang(config.llm), FakeNcbi()
    Workflow(config, path).run_all(llm_client=llm, ncbi_client=ncbi)
    gc.collect()
    assert llm.calls == {"classification": 0, "extraction": 0} and ncbi.queries == []
    report = json.loads((art / "report/metrics.json").read_text())
    assert report["extraction"]["tasks"] == report["pmc"]["study_tasks"] == 8


def test_ledger_reruns_a_finished_task_whose_output_is_gone(tmp_path):
    ledger = TaskLedger(tmp_path / "s.sqlite")
    out = tmp_path / "out.json"
    out.write_text("{}")
    ledger.ensure("t", "k", "fp")
    ledger.claim("t", "k")
    ledger.succeed("t", "k", output_path=str(out))
    assert ledger.ensure("t", "k", "fp").state == "succeeded"
    out.unlink()
    rec = ledger.ensure("t", "k", "fp")
    assert rec.state == "pending" and rec.output_path is None
    with ledger.connect() as conn:
        assert conn.execute("SELECT archive_reason FROM archived_attempts").fetchone()[0] == "output file missing"
