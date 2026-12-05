"""2-of-3 majority vote for trait classification, shuffled runs, run-1 reuse, review sheet and quality numbers."""
import csv
import gc
import json
from collections import Counter
from typing import ClassVar

import yaml
from helpers import FakeNcbi, FakeSGLang
from test_end_to_end import make_config

from gwas_pmc.config import load_config
from gwas_pmc.parquet_io import iter_parquet_rows
from gwas_pmc.workflow import Workflow


class DisagreeingRuns(FakeSGLang):
    """Keyword answers, except where a trait's n-th classification (= run n, with concurrency 1) is scripted:
    Height gets a spurious Hypertension label in run 2 only (1/3, discarded); Systolic blood pressure loses its label
    in run 3 (2/3, kept); Fasting glucose loses its label in runs 2 and 3 (1/3, discarded)."""

    SCRIPT: ClassVar[dict] = {("Height", 2): {"T0002"}, ("Systolic blood pressure", 3): set(),
              ("Fasting glucose", 2): set(), ("Fasting glucose", 3): set()}

    def __init__(self, config):
        super().__init__(config)
        self.seen = Counter()
        self.orders = []

    def complete_once(self, *, messages, **kw):
        prompt = messages[0]["content"]
        if "GWAS TRAITS TO CLASSIFY" not in prompt:
            return super().complete_once(messages=messages, **kw)
        result = super().complete_once(messages=messages, **kw)
        block = prompt.split("GWAS TRAITS TO CLASSIFY (each has a short id):", 1)[1].split("Return JSON only", 1)[0]
        items = json.loads(block.strip())
        self.orders.append([it["gwas_trait"] for it in items])
        data = json.loads(result.content)
        by_id = {it["id"]: it["gwas_trait"] for it in items}
        for out in data["items"]:
            trait = by_id[out["id"]]
            self.seen[trait] += 1
            scripted = self.SCRIPT.get((trait, self.seen[trait]))
            if scripted is not None:
                out["matches"] = [{"target_id": t, "confidence": "low", "rationale": "scripted"} for t in sorted(scripted)]
        import dataclasses
        return dataclasses.replace(result, content=json.dumps(data))


def test_two_of_three_vote_decides_output1(tmp_path):
    config, path = make_config(tmp_path, llm={"classification": {"batch_size": 2, "concurrency": 1}})
    wf = Workflow(config, path)
    llm = DisagreeingRuns(config.llm)
    results = wf.run_all(llm_client=llm, ncbi_client=FakeNcbi())
    wf.report()
    art = config.state.work_dir / "artifacts"

    # Every trait is classified once per run; run 1 alphabetical, runs 2-3 in their own (different) orders.
    plan = json.loads((art / "classification/batch_plan.json").read_text())["replicates"]
    traits = sorted(t for b in plan[0]["batches"] for t in b)
    flat = [[t for b in run["batches"] for t in b] for run in plan]
    assert flat[0] == traits and all(sorted(f) == traits for f in flat) and len({tuple(f) for f in flat}) == 3
    assert results["classification"]["batches"] == sum(len(run["batches"]) for run in plan)

    votes = {(r["disease_trait"], r["target_id"]): r for r in iter_parquet_rows(art / "classification/votes.parquet")}
    assert {k: (v["votes"], v["kept"]) for k, v in votes.items()} == {
        ("Fasting glucose", "T0003"): (1, False), ("Height", "T0002"): (1, False),
        ("LDL cholesterol levels", "T0001"): (3, True), ("Systolic blood pressure", "T0002"): (2, True)}
    assert votes[("Height", "T0002")]["confidences"] == [None, "low", None]

    # Discarded labels never reach downstream: not in results.parquet, Output 1 or the review sheet.
    kept = {(r["disease_trait"], r["target_id"]) for r in iter_parquet_rows(art / "classification/results.parquet") if r["target_id"]}
    assert kept == {("LDL cholesterol levels", "T0001"), ("Systolic blood pressure", "T0002")}
    assert results["snp_sets"]["target_counts"] == {"Hyperlipidemia": 2, "Hypertension": 1, "Hyperglycemia": 0}
    review = list(csv.DictReader((art / "review/classification_review.csv").open()))
    assert {(r["gwas_trait"], r["llm_votes"]) for r in review} == {("LDL cholesterol levels", "3/3"), ("Systolic blood pressure", "2/3")}

    q = json.loads((art / "report/quality.json").read_text())
    v = q["classification"]["vote"]
    assert (v["labels_proposed"], v["labels_kept"], v["labels_discarded"]) == (4, 2, 2)
    assert v["labels_by_votes"] == {"1": 2, "2": 1, "3": 1}
    assert v["traits_identical_in_all_runs"] == 1                       # only LDL cholesterol levels
    assert v["vs_run1_only"] == {"run_labels": 3, "kept_not_in_run": 0, "run_labels_discarded": 1}
    assert q["classification"]["output1_effect_before_expert_review"]["pairs_removed_by_vote"] == 1   # T0003 x rs300
    funnel = q["answer_checks"]["classification"]["checks"]
    assert funnel[-1]["evaluated"] - funnel[-1]["failed"] == q["answer_checks"]["classification"]["accepted_answers"]
    assert "## Quality controls" in (art / "report/metrics.md").read_text()

    # Lineage: every exported study points back to its article, model answer and checks; every rsID to its votes.
    prov = json.loads((art / "export/provenance/T0002.json").read_text())
    assert prov["output1_by_rsid"]["rs200"]["gwas_traits"] == [
        {"gwas_trait": "Systolic blood pressure", "accepted_by": "llm_vote", "votes": "2/3"}]
    study = prov["retained_studies"][0]
    assert study["task_key"].startswith("T0002:rs200:") and study["source"]["parser_version"] == "jats-evidence-v2"
    assert study["checks"]["filter"] == {"status_relevant": True, "variant_type_substitution": True,
                                         "allele_details_nonempty": True}
    assert (art / study["model_answer"]["raw_response"]).exists() and study["model_answer"]["raw_response_sha256"]


def test_existing_single_run_is_reused_as_run_one(tmp_path):
    config, path = make_config(tmp_path, llm={"classification": {"batch_size": 2, "replicates": 1, "min_votes": 1}})
    wf = Workflow(config, path)
    wf.preprocess()
    llm = FakeSGLang(config.llm)
    first = wf.classify(llm)
    del wf
    gc.collect()
    cfg = yaml.safe_load((tmp_path / "config.yaml").read_text())
    cfg["llm"]["classification"].update({"replicates": 3, "min_votes": 2})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    config, path = load_config(tmp_path / "config.yaml")
    second = Workflow(config, path).classify(llm)
    assert second["batches_per_run"][0] == first["batches"]
    assert llm.calls["classification"] == first["batches"] + sum(second["batches_per_run"][1:])   # run 1 not repeated


def test_min_confidence_is_retired_and_voting_needs_sampling(tmp_path):
    import pytest
    make_config(tmp_path, snp_sets={"min_confidence": "low"})           # old configs keep working
    with pytest.raises(ValueError, match="min_confidence was removed"):
        make_config(tmp_path, snp_sets={"min_confidence": "high"})
    with pytest.raises(ValueError, match="temperature > 0"):
        make_config(tmp_path, llm={"temperature": 0.0})
    with pytest.raises(ValueError, match="min_votes cannot exceed"):
        make_config(tmp_path, llm={"classification": {"replicates": 1, "min_votes": 2}})
