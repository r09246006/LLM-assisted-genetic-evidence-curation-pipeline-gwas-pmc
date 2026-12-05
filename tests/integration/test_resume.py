"""Three-highs run 3: changing minimum_output_tokens re-ran all 5,256 finished extractions, and 5 articles longer
than the model context blocked export. Finished work must be kept, and changed inputs must stop before any LLM call."""
import gc
import importlib.util
import json
from pathlib import Path

import pytest
import yaml
from helpers import FakeNcbi, FakeSGLang
from test_end_to_end import make_config

from gwas_pmc.config import load_config
from gwas_pmc.extraction.runner import (
    TASK_TYPE,
    _load_article,
    extraction_fingerprint_basis,
    iter_study_pairs,
    legacy_extraction_fingerprint,
    task_key,
)
from gwas_pmc.workflow import Workflow

ROOT = Path(__file__).resolve().parents[2]


def reload(tmp_path, **llm_extraction):
    """Same config with changed llm.extraction (or top-level llm) settings, like editing the YAML between runs."""
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    for k, v in llm_extraction.items():
        if k in ("temperature", "context_window"):
            cfg["llm"][k] = v
        else:
            cfg["llm"]["extraction"][k] = v
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    return load_config(tmp_path / "config.yaml")


def first_run(tmp_path):
    config, path = make_config(tmp_path)
    wf = Workflow(config, path)
    llm = FakeSGLang(config.llm)
    results = wf.run_all(llm_client=llm, ncbi_client=FakeNcbi())
    assert results["extraction"]["failed"] == 0
    del wf
    gc.collect()  # release the work-dir lock
    return config, llm.calls["extraction"]


def test_budget_settings_never_rerun_finished_extractions(tmp_path):
    first_run(tmp_path)
    config, path = reload(tmp_path, minimum_output_tokens=256, output_token_cap=60000, context_safety_margin=1024)
    llm = FakeSGLang(config.llm)
    result = Workflow(config, path).extract(llm)
    assert llm.calls["extraction"] == 0
    assert result["succeeded"] == result["tasks"] and result["failed"] == 0


def test_changed_inputs_stop_before_any_llm_call_unless_reextract(tmp_path):
    first_run(tmp_path)
    config, path = reload(tmp_path, temperature=0.7)
    llm = FakeSGLang(config.llm)
    wf = Workflow(config, path)
    with pytest.raises(RuntimeError, match="8 finished extractions in scope would be re-run.*--reextract"):
        wf.extract(llm)
    assert llm.calls["extraction"] == 0
    del wf
    gc.collect()
    result = Workflow(config, path, reextract=True).extract(llm)
    assert llm.calls["extraction"] == 8 and result["succeeded"] == 8


def test_rekey_script_keeps_extractions_made_with_old_fingerprints(tmp_path, capsys):
    config, _ = first_run(tmp_path)
    # Rewrite the stored fingerprints the way 0.3.0 computed them: half with the first run's budget, half with the
    # rerun's (as in the three-highs work dir), plus one task whose temperature differed (must not be kept).
    from gwas_pmc.state import TaskLedger
    ledger = TaskLedger(config.state.work_dir / "state.sqlite")
    pairs = list(iter_study_pairs(config.state.work_dir / "artifacts/extraction/study_pairs.parquet"))
    legacy = [(131072, 32768, 8192, 512), (131072, 60000, 256, 512)]
    with ledger.connect() as conn:
        for i, pair in enumerate(pairs):
            article, article_hash = _load_article(ledger, pair["pmcid"])
            basis = extraction_fingerprint_basis(config, pair, article_hash, article["article_text"])
            if i == 0:
                basis = {**basis, "temperature": 0.5}
            cw, cap, mn, mg = legacy[i % 2]
            old = legacy_extraction_fingerprint(basis, context_window=cw, output_token_cap=cap,
                                                minimum_output_tokens=mn, context_safety_margin=mg)
            conn.execute("UPDATE tasks SET input_fingerprint=? WHERE task_type=? AND task_key=?", (old, TASK_TYPE, task_key(pair)))
        conn.commit()

    spec = importlib.util.spec_from_file_location("rekey", ROOT / "scripts/rekey_extraction_tasks.py")
    rekey = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rekey)
    args = ["--config", str(tmp_path / "config.yaml"), "--context-window", "131072",
            "--output-token-cap", "32768", "60000", "--minimum-output-tokens", "8192", "256", "--context-safety-margin", "512"]
    rekey.main(args)
    out = capsys.readouterr().out
    assert "succeeded tasks to rekey: 7" in out and "will re-run): 1" in out and "dry run" in out
    rekey.main(args + ["--apply"])
    assert "rekeyed 7 tasks" in capsys.readouterr().out

    llm = FakeSGLang(config.llm)
    with pytest.raises(RuntimeError, match="1 finished extractions"):
        Workflow(config, tmp_path / "config.yaml").extract(llm)    # only the temperature-changed task is flagged
    gc.collect()
    Workflow(config, tmp_path / "config.yaml", reextract=True).extract(llm)
    assert llm.calls["extraction"] == 1


class TooLongForOneArticle(FakeSGLang):
    def count_chat_tokens(self, messages):
        n = super().count_chat_tokens(messages)
        return 761_928 if "Variant study 2002" in messages[0]["content"] else n


def test_article_longer_than_context_is_excluded_not_a_failure(tmp_path):
    config, path = make_config(tmp_path, llm={"context_window": 131072,
                                              "extraction": {"output_token_cap": 4096, "minimum_output_tokens": 256}})
    wf = Workflow(config, path)
    results = wf.run_all(llm_client=TooLongForOneArticle(config.llm), ncbi_client=FakeNcbi())
    ext = results["extraction"]
    assert ext["failed"] == 0 and ext["exceeds_context"] == 1 and ext["succeeded"] == ext["tasks"] - 1
    art = config.state.work_dir / "artifacts"
    listed = json.loads((art / "extraction/exceeds_context.json").read_text())["tasks"]
    assert listed == [{"task_key": "T0002:rs200:PMC2002", "input_tokens": 761_928, "context_window": 131072}]
    assert results["export"]["excluded_exceeds_context"] == 1 and results["export"]["incomplete_extractions"] == 0
    report = json.loads((art / "report/metrics.json").read_text())
    assert report["extraction"]["exceeds_context"] == 1
    assert "article longer than the model context | 1 |" in (art / "report/metrics.md").read_text()
