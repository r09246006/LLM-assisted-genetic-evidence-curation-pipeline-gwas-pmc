"""Regression: transformers 5 returns a BatchEncoding from apply_chat_template; len() of it is 2."""
import pytest

from gwas_pmc.config import LlmConfig
from gwas_pmc.llm.client import SGLangClient, token_id_count


def test_token_id_count_handles_all_return_shapes():
    assert token_id_count([1, 2, 3, 4]) == 4
    assert token_id_count({"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}) == 3
    assert token_id_count({"input_ids": [[1, 2, 3, 4, 5]], "attention_mask": [[1] * 5]}) == 5
    with pytest.raises(ValueError):
        token_id_count([[1], [2]])


def test_count_chat_tokens_with_real_transformers_tokenizer():
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    tk = Tokenizer(models.WordLevel({"[UNK]": 0, "user": 1, "hello": 2}, unk_token="[UNK]"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]")
    tok.chat_template = "{% for m in messages %}{{ m['role'] }} {{ m['content'] }} {% endfor %}"
    client = SGLangClient(LlmConfig())
    client._tokenizer = tok
    n = client.count_chat_tokens([{"role": "user", "content": "hello " * 50}])
    assert n == 51  # "user" + 50 x "hello"; the v0.1 code returned 2 here on transformers 5.x


def test_tokenizer_is_loaded_once_when_workers_start_together(monkeypatch):
    """Three-highs runs: the first extraction workers raced on `import transformers`, failing one attempt each."""
    import sys
    import threading
    import time
    import types

    loads = []

    class SlowAutoTokenizer:
        @staticmethod
        def from_pretrained(name, revision=None):
            loads.append(name)
            time.sleep(0.05)  # widen the window in which other workers arrive
            return types.SimpleNamespace(chat_template="x", name_or_path=name)

    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoTokenizer=SlowAutoTokenizer))
    client = SGLangClient(LlmConfig())
    got, start = [], threading.Barrier(8)

    def worker():
        start.wait()
        got.append(client._get_tokenizer())

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(loads) == 1 and len(got) == 8 and all(g is got[0] for g in got)
