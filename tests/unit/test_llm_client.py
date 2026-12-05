import pytest
import requests

from gwas_pmc.config import LlmConfig
from gwas_pmc.llm.client import IncompleteCompletionError, LlmTransportError, SGLangClient


class Resp:
    def __init__(self, status=200, body=None):
        self.status_code = status
        self._body = body or {}
        self.headers = {}
        self.text = "context length exceeded"

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class Session:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.posts = []

    def post(self, url, json=None, timeout=None):
        self.posts.append(json)
        return self.responses.pop(0)


def client_with(responses, **cfg):
    c = SGLangClient(LlmConfig(transport_backoff_base_seconds=0.001, transport_backoff_max_seconds=0.001, **cfg))
    c.session = Session(responses)
    return c


def test_reasoning_budget_exhaustion_is_reported_as_incomplete_not_transport():
    body = {"choices": [{"message": {"content": None, "reasoning_content": "x" * 900}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 2000, "completion_tokens": 10000}}
    c = client_with([Resp(body=body)])
    with pytest.raises(IncompleteCompletionError) as err:
        c.complete_once(messages=[{"role": "user", "content": "x"}], max_tokens=10000, input_tokens=10)
    assert err.value.finish_reason == "length"
    assert err.value.metadata()["response_usage"]["completion_tokens"] == 10000
    assert err.value.metadata()["reasoning_chars"] == 900
    assert len(c.session.posts) == 1  # not resent by the transport loop


def test_truncated_content_with_length_finish_is_rejected():
    body = {"choices": [{"message": {"content": '{"items": ['}, "finish_reason": "length"}]}
    with pytest.raises(IncompleteCompletionError):
        client_with([Resp(body=body)]).complete_once(messages=[{"role": "user", "content": "x"}], max_tokens=5, input_tokens=1)


def test_non_transient_http_error_fails_fast():
    c = client_with([Resp(status=400), Resp(status=400)])
    with pytest.raises(LlmTransportError, match="HTTP 400"):
        c.complete_once(messages=[{"role": "user", "content": "x"}], max_tokens=5, input_tokens=1)
    assert len(c.session.posts) == 1


def test_stage_request_body_overrides_global():
    body = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}
    c = client_with([Resp(body=body)], extra_request_body={"reasoning_effort": "high"})
    r = c.complete_once(messages=[{"role": "user", "content": "x"}], max_tokens=5, input_tokens=1,
                        extra_request_body={"reasoning_effort": "medium"})
    assert c.session.posts[0]["reasoning_effort"] == "medium"
    assert r.finish_reason == "stop"
