import requests

from gwas_pmc.config import NcbiConfig
from gwas_pmc.pmc.client import NcbiClient


class FakeResponse:
    def __init__(self, status=200, payload=None, headers=None, content=b"x"):
        self.status_code = status
        self._payload = payload or {}
        self.headers = headers or {}
        self.content = content
        self.ok = 200 <= status < 300

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params, timeout))
        return self.responses.pop(0)


def payload(count, ids):
    return {"esearchresult": {"count": str(count), "idlist": [str(x) for x in ids]}}


def test_search_limit_30_is_applied_and_truncation_recorded():
    session = FakeSession([FakeResponse(payload=payload(50, range(1, 31)))])
    cfg = NcbiConfig(rate_limit_per_second=1000, search_result_limit=30)
    client = NcbiClient(cfg, session=session, sleep=lambda _: None, monotonic=lambda: 0.0)
    result = client.search_pmc("rs123")
    assert result.returned_count == 30
    assert result.total_count == 50
    assert result.truncated is True
    assert result.limit == 30
    assert result.pmcids[0] == "PMC1"


def test_retry_after_is_respected_on_429():
    sleeps = []
    session = FakeSession([
        FakeResponse(status=429, headers={"Retry-After": "2"}),
        FakeResponse(payload=payload(1, [123])),
    ])
    cfg = NcbiConfig(rate_limit_per_second=1000, max_attempts=2, search_result_limit=30)
    client = NcbiClient(cfg, session=session, sleep=sleeps.append, monotonic=lambda: 0.0)
    result = client.search_pmc("rs123")
    assert result.pmcids == ["PMC123"]
    assert any(abs(x - 2.0) < 1e-9 for x in sleeps)


def test_credentials_never_appear_in_errors_and_truncated_transfers_retry():
    import pytest
    from gwas_pmc.pmc.client import NcbiHTTPError

    class Bad(FakeResponse):
        def raise_for_status(self):
            raise requests.HTTPError(
                "400 Client Error: Bad Request for url: https://eutils/efetch.fcgi?tool=t&email=me%40x.org&api_key=0123456789abcdef&id=PMC1",
                response=self)

    cfg = NcbiConfig(rate_limit_per_second=1000, max_attempts=3)
    client = NcbiClient(cfg, session=FakeSession([Bad(status=400)]), sleep=lambda _: None, monotonic=lambda: 0.0)
    with pytest.raises(NcbiHTTPError) as err:
        client.fetch_pmc_xml("PMC1")
    assert "0123456789abcdef" not in str(err.value) and "me%40x.org" not in str(err.value)
    assert err.value.response.status_code == 400

    class Flaky(FakeSession):
        def get(self, url, params=None, timeout=None):
            self.calls.append(url)
            if len(self.calls) == 1:
                raise requests.exceptions.ChunkedEncodingError("Response ended prematurely")
            return FakeResponse(content=b"<article/>")

    session = Flaky([])
    client = NcbiClient(cfg, session=session, sleep=lambda _: None, monotonic=lambda: 0.0)
    assert client.fetch_pmc_xml("PMC1") == b"<article/>"
    assert len(session.calls) == 2


def test_legacy_ledger_400_is_classified_unavailable(tmp_path):
    from gwas_pmc.pmc.runner import FETCH, PERMANENT_ERROR_RE
    from gwas_pmc.state import TaskLedger
    ledger = TaskLedger(tmp_path / "s.sqlite")
    ledger.ensure(FETCH, "PMC1", "fp")
    ledger.claim(FETCH, "PMC1")
    ledger.fail(FETCH, "PMC1", "400 Client Error: Bad Request for url: x", terminal=True)
    assert ledger.last_attempt_metadata(FETCH, "PMC1") == {}
    assert PERMANENT_ERROR_RE.match(ledger.get(FETCH, "PMC1").last_error)
