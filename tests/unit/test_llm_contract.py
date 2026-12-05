import json

import pytest

from gwas_pmc.classification.runner import _run_batch
from gwas_pmc.config import WorkflowConfig
from gwas_pmc.llm.client import CompletionResult, ContextOverflowError, SGLangClient
from gwas_pmc.state import ArtifactStore, TaskLedger


class FakeClient:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.bodies = []

    def count_chat_tokens(self, messages):
        return 100

    def complete_once(self, *, messages, max_tokens, input_tokens=None, response_schema=None, transport_attempts=4, extra_request_body=None):
        self.prompts.append(json.loads(json.dumps(messages)))
        self.bodies.append(extra_request_body)
        content = self.responses.pop(0)
        if isinstance(content, Exception):
            raise content
        return CompletionResult(content=content, response_json={"usage": {}}, input_tokens=input_tokens or 100, requested_max_tokens=max_tokens, finish_reason="stop")


def config():
    return WorkflowConfig.model_validate({
        "version": 1,
        "input": {"gwas_archive": "x", "target_traits": ["glucose"]},
        "llm": {"classification": {"max_attempts": 2}},
    })


def test_invalid_classification_retry_uses_identical_clean_prompt(tmp_path):
    valid = json.dumps({
        "items": [{
            "id": "G001",
            "matches": [{"target_id": "T0001", "confidence": "high", "rationale": "Direct glucose phenotype."}],
        }]
    })
    client = FakeClient(["not json", valid])
    ledger = TaskLedger(tmp_path / "state.sqlite")
    artifacts = ArtifactStore(tmp_path / "artifacts")
    ok = _run_batch(
        config=config(), batch=["Fasting glucose"], replicate=1, ledger=ledger, artifacts=artifacts, client=client
    )
    assert ok
    assert len(client.prompts) == 2
    assert client.prompts[0] == client.prompts[1]
    assert "not json" not in client.prompts[1][0]["content"]


def test_extraction_budget_is_dynamic_and_overflow_is_explicit():
    cfg = config()
    cfg.llm.context_window = 10000
    cfg.llm.extraction.output_token_cap = 4000
    cfg.llm.extraction.minimum_output_tokens = 1000
    cfg.llm.extraction.context_safety_margin = 500
    client = SGLangClient(cfg.llm)
    client.count_chat_tokens = lambda messages: 7000
    input_tokens, max_tokens = client.extraction_max_tokens([{"role": "user", "content": "x"}])
    assert input_tokens == 7000
    assert max_tokens == 2500

    client.count_chat_tokens = lambda messages: 8600
    with pytest.raises(ContextOverflowError):
        client.extraction_max_tokens([{"role": "user", "content": "x"}])
