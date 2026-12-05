"""Derived stages never mix stale and current inputs (Output 1 vs PMC candidates, filter vs export)."""
import csv
import gc
import json

import pytest
import yaml
from helpers import FakeNcbi, FakeSGLang
from test_end_to_end import make_config

from gwas_pmc.config import load_config
from gwas_pmc.workflow import Workflow


def finished_run(tmp_path):
    config, path = make_config(tmp_path)
    wf = Workflow(config, path)
    llm = FakeSGLang(config.llm)
    wf.run_all(llm_client=llm, ncbi_client=FakeNcbi())
    del wf
    gc.collect()
    return config, llm


def with_overrides(tmp_path, rows):
    overrides = tmp_path / "expert.csv"
    with overrides.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["gwas_trait", "target", "expert_decision"])
        w.writeheader()
        w.writerows(rows)
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg["snp_sets"] = {"overrides_csv": "expert.csv"}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    return load_config(tmp_path / "config.yaml")


def test_pairs_removed_from_output1_leave_the_extraction_scope(tmp_path):
    finished_run(tmp_path)
    config, path = with_overrides(tmp_path, [{"gwas_trait": "Fasting glucose", "target": "Hyperglycemia",
                                              "expert_decision": "exclude"}])
    wf = Workflow(config, path)
    wf.snp_sets()                                    # Output 1 shrinks; pmc is not re-run
    llm = FakeSGLang(config.llm)
    result = wf.extract(llm)
    assert result["scope"]["excluded"]["not_in_output1"] == 3                # T0003 x rs300: 3 candidate articles
    assert "Hyperglycemia" not in result["scope"]["tasks_by_target"]
    assert llm.calls["extraction"] == 0


def test_pairs_added_to_output1_require_pmc(tmp_path):
    finished_run(tmp_path)
    config, path = with_overrides(tmp_path, [{"gwas_trait": "Height", "target": "Hypertension", "expert_decision": "include"}])
    wf = Workflow(config, path)
    wf.snp_sets()
    with pytest.raises(RuntimeError, match="not searched.*run `gwas-pmc pmc` first"):
        wf.extract(FakeSGLang(config.llm))
    with pytest.raises(RuntimeError, match="not searched"):
        wf.plan()
    wf.pmc(FakeNcbi())                               # only the new pair is searched
    assert wf.extract(FakeSGLang(config.llm))["failed"] == 0


def test_export_recomputes_the_filter(tmp_path):
    config, _ = finished_run(tmp_path)
    decisions = config.state.work_dir / "artifacts/filter/decisions.parquet"
    decisions.unlink()                               # stale or missing decisions must not be trusted
    wf = Workflow(config, tmp_path / "config.yaml")
    result = wf.export()
    assert decisions.exists() and result["incomplete_extractions"] == 0
    hl = json.loads(next((config.state.work_dir / "artifacts/export").glob("T0001_*.json")).read_text())
    assert all(len(v) == 2 for v in hl.values())
