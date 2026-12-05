import json

import pytest

from gwas_pmc.classification.runner import _batch_key, _run_batch, materialize_classification_results
from gwas_pmc.config import WorkflowConfig
from gwas_pmc.export import allele_check
from gwas_pmc.llm.client import CompletionResult, IncompleteCompletionError
from gwas_pmc.llm.parsing import ModelOutputError, validate_classification_semantics, validate_extraction_semantics
from gwas_pmc.lookup import parse_variant
from gwas_pmc.prompt_templates import render_classification_prompt
from gwas_pmc.schemas.classification import TraitClassificationBatch
from gwas_pmc.state import ArtifactStore, TaskLedger
from test_filtering import extraction


def cfg():
    return WorkflowConfig.model_validate({
        "input": {"gwas_archive": "x", "target_traits": [{"name": "Hyperglycemia", "definition": "Glucose/HbA1c levels, T2D."}]},
        "llm": {"classification": {"max_attempts": 2, "replicates": 1, "min_votes": 1}},
    })


class Fake:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def count_chat_tokens(self, messages):
        return 50

    def complete_once(self, **kw):
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return CompletionResult(out, {"usage": {"completion_tokens": 5}}, 50, kw["max_tokens"], "stop")


def test_prompt_sends_ids_and_expert_definition():
    prompt, _ = render_classification_prompt(cfg().input.target_traits, ["Fasting\xa0glucose", "Height"])
    assert '"id": "G001"' in prompt and '"id": "G002"' in prompt
    assert "Glucose/HbA1c levels, T2D." in prompt


def test_id_validation():
    ok = TraitClassificationBatch.model_validate({"items": [{"id": "G001", "matches": []}, {"id": "G002", "matches": []}]})
    validate_classification_semantics(ok, ["G001", "G002"], {"T0001"})
    missing = TraitClassificationBatch.model_validate({"items": [{"id": "G001", "matches": []}]})
    with pytest.raises(ModelOutputError, match="do not match"):
        validate_classification_semantics(missing, ["G001", "G002"], {"T0001"})
    dup = TraitClassificationBatch.model_validate({"items": [{"id": "G001", "matches": []}] * 2})
    with pytest.raises(ModelOutputError, match="duplicate"):
        validate_classification_semantics(dup, ["G001"], {"T0001"})


def test_exact_trait_strings_survive_classification_even_with_nbsp(tmp_path):
    """v0.1 failed batches when the model normalised a non-breaking space while echoing the trait."""
    batch = ["Anti-human herpes\xa0virus\xa06 IgG", "Fasting glucose"]
    reply = json.dumps({"items": [
        {"id": "G002", "matches": [{"target_id": "T0001", "confidence": "high", "rationale": "glucose"}]},
        {"id": "G001", "matches": []},
    ]})
    ledger, art = TaskLedger(tmp_path / "s.sqlite"), ArtifactStore(tmp_path / "a")
    incomplete = IncompleteCompletionError("no content", finish_reason="length", usage={"completion_tokens": 9}, reasoning_chars=10)
    assert _run_batch(config=cfg(), batch=batch, replicate=1, ledger=ledger, artifacts=art, client=Fake([incomplete, reply]))
    with ledger.connect() as conn:
        meta = json.loads(conn.execute("SELECT request_metadata_json FROM attempts WHERE attempt_no=1").fetchone()[0])
    assert meta["finish_reason"] == "length" and meta["error_type"] == "IncompleteCompletionError"
    assert meta["failed_check"] == "complete_answer"
    from gwas_pmc.quality import answer_checks
    stats = answer_checks(ledger, "trait_classification")
    assert {c["check"]: c["failed"] for c in stats["checks"]}["complete_answer"] == 1
    assert stats["tasks"]["succeeded_after_retry"] == 1 and stats["accepted_answers"] == 1
    import pyarrow.parquet as pq
    path, _ = materialize_classification_results(config=cfg(), plans={1: [batch]}, ledger=ledger, artifacts=art)
    rows = pq.read_table(path).to_pylist()
    assert {r["disease_trait"] for r in rows} == set(batch)
    assert [r["target_id"] for r in rows if r["disease_trait"] == "Fasting glucose"] == ["T0001"]


def test_retry_failed_archives_history_and_restarts_budget(tmp_path):
    batch = ["Fasting glucose"]
    ledger, art = TaskLedger(tmp_path / "s.sqlite"), ArtifactStore(tmp_path / "a")
    assert not _run_batch(config=cfg(), batch=batch, replicate=1, ledger=ledger, artifacts=art, client=Fake(["bad", "bad"]))
    key = _batch_key(batch)
    assert ledger.get("trait_classification", key).state == "failed"
    assert ledger.reset_failed("trait_classification") == 1
    reply = json.dumps({"items": [{"id": "G001", "matches": []}]})
    assert _run_batch(config=cfg(), batch=batch, replicate=1, ledger=ledger, artifacts=art, client=Fake([reply]))
    with ledger.connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM archived_attempts").fetchone()[0] == 2
    archived = list((tmp_path / "a" / "classification" / "attempts" / key).glob("*.archived-*"))
    assert len(archived) == 2


def test_quote_check_tolerates_presentation_differences_only():
    from gwas_pmc.llm.quotes import verify_quote

    article = "HDL\u2011C rose by\xa00.2 mmol/L in carriers."
    assert verify_quote("HDL-C rose by 0.2 mmol/L in carriers.", article).status == "verbatim"
    changed = verify_quote("HDL-C rose by 0.3 mmol/L in carriers.", article)
    assert changed.status == "unverified" and changed.quote is None


def test_allele_check_and_variant_parsing():
    assert allele_check(["A"], ["A", "G"]) == "consistent"
    assert allele_check(["C"], ["G"]) == "possible_strand_flip"
    assert allele_check(["A"], []) == "no_catalog_allele"
    assert parse_variant("RS7412-ct") == ("rs7412", ("C", "T"))
    with pytest.raises(ValueError):
        parse_variant("rs7412")


def test_search_term_edit_does_not_invalidate_classification():
    from gwas_pmc.classification.runner import classification_task_fingerprint
    base = {"input": {"gwas_archive": "x", "target_traits": [{"name": "Hypertension", "definition": "BP."}]}}
    edited = {"input": {"gwas_archive": "x", "target_traits": [{"name": "Hypertension", "definition": "BP.", "search_term": "hypertension OR blood pressure"}]}}
    redefined = {"input": {"gwas_archive": "x", "target_traits": [{"name": "Hypertension", "definition": "Blood pressure."}]}}
    fp = lambda c: classification_task_fingerprint(WorkflowConfig.model_validate(c), ["Systolic blood pressure"])
    assert fp(base) == fp(edited)
    assert fp(base) != fp(redefined)


def test_echoed_trait_text_is_tolerated(tmp_path):
    batch = ["Fasting glucose"]
    reply = json.dumps({"items": [{"id": "G001", "gwas_trait": "Fasting glucose", "matches": []}]})
    ledger, art = TaskLedger(tmp_path / "s.sqlite"), ArtifactStore(tmp_path / "a")
    assert _run_batch(config=cfg(), batch=batch, replicate=1, ledger=ledger, artifacts=art, client=Fake([reply]))


def test_fingerprint_change_archives_history_and_report_counts_it(tmp_path):
    from gwas_pmc.report import task_stats
    ledger = TaskLedger(tmp_path / "s.sqlite")
    raw = tmp_path / "attempt_01.txt"
    raw.write_text("old answer")
    ledger.ensure("trait_classification", "k", "v1")
    ledger.claim("trait_classification", "k")
    ledger.succeed("trait_classification", "k", raw_response_path=str(raw),
                   request_metadata={"response_usage": {"prompt_tokens": 100, "completion_tokens": 10}})
    ledger.ensure("trait_classification", "k", "v2")          # e.g. prompt v1 -> v2
    assert not raw.exists() and list(tmp_path.glob("attempt_01.txt.archived-*"))
    ledger.claim("trait_classification", "k")
    ledger.succeed("trait_classification", "k", request_metadata={"response_usage": {"prompt_tokens": 50, "completion_tokens": 5}})
    stats = task_stats(ledger, "trait_classification")
    assert stats["attempts"] == 2 and stats["archived_attempts"] == 1
    assert stats["prompt_tokens"] == 150
    assert stats["succeeded_first_attempt"] == 0   # has history, so not a clean first-attempt success


def test_legacy_attempts_are_mapped_to_checks():
    from gwas_pmc.quality import _check_of
    row = lambda meta, err: {"request_metadata_json": json.dumps(meta), "error": err}  # noqa: E731
    assert _check_of(row({"failed_check": "schema"}, "x")) == "schema"
    assert _check_of(row({"error_type": "ModelOutputError"}, "model output is not parseable JSON")) == "json"
    assert _check_of(row({"error_type": "ModelOutputError"}, "main_result_quote is not present verbatim")) == "semantic"
    assert _check_of(row({"error_type": "ContextOverflowError"}, "prompt uses 9 tokens")) == "token_budget"
    assert _check_of(row({"error_type": "RuntimeError"}, "transformers is required")) == "other"
