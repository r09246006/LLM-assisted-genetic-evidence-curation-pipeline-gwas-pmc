from __future__ import annotations

import os
import random
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import requests

from gwas_pmc.config import LlmConfig


TRANSIENT_STATUS = {408, 429, 500, 502, 503, 504}


class LlmTransportError(RuntimeError):
    pass


class ContextOverflowError(RuntimeError):
    """The prompt leaves less than the minimum output budget: deterministic for this article and context window."""

    def __init__(self, message: str, *, input_tokens: int | None = None):
        super().__init__(message)
        self.input_tokens = input_tokens


class IncompleteCompletionError(RuntimeError):
    """The server answered, but without usable final content.

    Typical cause with GPT-OSS: reasoning consumed the whole max_tokens budget (finish_reason="length"),
    so message.content is null or truncated. This is a model-attempt failure (retryable), not transport.
    """

    def __init__(
        self, message: str, *, finish_reason: str | None, usage: dict | None, reasoning_chars: int | None,
        content: str | None = None,
    ):
        super().__init__(message)
        self.content = content if isinstance(content, str) else None
        self.finish_reason = finish_reason
        self.usage = usage
        self.reasoning_chars = reasoning_chars

    def metadata(self) -> dict[str, Any]:
        return {"finish_reason": self.finish_reason, "response_usage": self.usage, "reasoning_chars": self.reasoning_chars}


@dataclass(frozen=True)
class CompletionResult:
    content: str
    response_json: dict[str, Any]
    input_tokens: int
    requested_max_tokens: int
    finish_reason: str | None = None


def token_id_count(encoded: Any) -> int:
    """Length of an ``apply_chat_template(..., tokenize=True)`` result across transformers versions.

    transformers 4.x returns ``list[int]``; transformers 5.x returns a ``BatchEncoding`` mapping by
    default, whose ``len()`` is the number of keys (2), not the number of tokens.
    """
    if isinstance(encoded, Mapping) or hasattr(encoded, "keys"):
        encoded = encoded["input_ids"]
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, (list, tuple)) and encoded and isinstance(encoded[0], (list, tuple)):
        if len(encoded) != 1:
            raise ValueError("expected a single chat sequence, got a batch")
        encoded = encoded[0]
    if not isinstance(encoded, (list, tuple)):
        raise TypeError(f"unexpected chat-template output type: {type(encoded).__name__}")
    return len(encoded)


class SGLangClient:
    """Minimal OpenAI-compatible client for a separately managed SGLang server."""

    def __init__(self, config: LlmConfig):
        self.config = config
        self.session = requests.Session()
        api_key = os.getenv(config.api_key_env)
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"
        self._tokenizer = None
        # Extraction workers share one client; without the lock each thread imported transformers and loaded the
        # tokenizer at once on the first requests of a run, and a racing import failed one attempt per worker.
        self._tokenizer_lock = threading.Lock()

    @property
    def chat_url(self) -> str:
        return self.config.base_url.rstrip("/") + "/chat/completions"

    @property
    def models_url(self) -> str:
        return self.config.base_url.rstrip("/") + "/models"

    def preflight(self) -> dict[str, Any]:
        response = self.session.get(
            self.models_url,
            timeout=(self.config.connect_timeout_seconds, min(30.0, self.config.read_timeout_seconds)),
        )
        response.raise_for_status()
        payload = response.json()
        ids = [item.get("id") for item in payload.get("data", []) if isinstance(item, dict)]
        info: dict[str, Any] = {"configured_model": self.config.model, "served_model_ids": ids}
        # SGLang exposes this endpoint, but keep it best-effort so OpenAI-compatible proxies still work.
        root = self.config.base_url.rstrip("/")
        if root.endswith("/v1"):
            root = root[:-3]
        try:
            server = self.session.get(
                root.rstrip("/") + "/get_server_info",
                timeout=(self.config.connect_timeout_seconds, min(10.0, self.config.read_timeout_seconds)),
            )
            if server.ok:
                info["sglang_server_info"] = server.json()
        except Exception:
            info["sglang_server_info"] = None
        return info

    def tokenizer_metadata(self) -> dict[str, Any]:
        tok = self._get_tokenizer()
        init_kwargs = getattr(tok, "init_kwargs", {}) or {}
        return {
            "name_or_path": getattr(tok, "name_or_path", self.config.tokenizer),
            "configured_revision": self.config.tokenizer_revision,
            "commit_hash": init_kwargs.get("_commit_hash"),
            "class": type(tok).__name__,
        }

    def _get_tokenizer(self):
        if self._tokenizer is None:
            with self._tokenizer_lock:
                if self._tokenizer is None:
                    try:
                        from transformers import AutoTokenizer
                    except ImportError as exc:
                        raise RuntimeError(f"transformers is required for exact prompt token counting ({exc})") from exc
                    tok = AutoTokenizer.from_pretrained(self.config.tokenizer, revision=self.config.tokenizer_revision)
                    if getattr(tok, "chat_template", None) is None:
                        raise RuntimeError(
                            "configured tokenizer has no chat template; exact chat prompt token counting is unavailable")
                    self._tokenizer = tok
        return self._tokenizer

    def count_chat_tokens(self, messages: list[dict[str, str]]) -> int:
        tokenizer = self._get_tokenizer()
        try:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        except TypeError:  # very old transformers without return_dict
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
        return token_id_count(ids)

    def extraction_max_tokens(self, messages: list[dict[str, str]]) -> tuple[int, int]:
        input_tokens = self.count_chat_tokens(messages)
        e = self.config.extraction
        available = self.config.context_window - input_tokens - e.context_safety_margin
        requested = min(e.output_token_cap, available)
        if requested < e.minimum_output_tokens:
            raise ContextOverflowError(
                f"prompt uses {input_tokens} tokens; only {available} output tokens remain "
                f"after safety margin, below minimum {e.minimum_output_tokens}",
                input_tokens=input_tokens,
            )
        return input_tokens, requested

    def complete_once(
        self,
        *,
        messages: list[dict[str, str]],
        max_tokens: int,
        input_tokens: int | None = None,
        response_schema: dict | None = None,
        transport_attempts: int | None = None,
        extra_request_body: dict[str, Any] | None = None,
    ) -> CompletionResult:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": self.config.temperature,
            "separate_reasoning": self.config.separate_reasoning,
            **(self.config.extra_request_body if extra_request_body is None else extra_request_body),
        }
        if self.config.use_json_schema_response_format and response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": True, "schema": response_schema},
            }

        transport_attempts = transport_attempts or self.config.transport_max_attempts
        last_error: Exception | None = None
        for attempt in range(1, transport_attempts + 1):
            try:
                response = self.session.post(
                    self.chat_url,
                    json=payload,
                    timeout=(self.config.connect_timeout_seconds, self.config.read_timeout_seconds),
                )
                if response.status_code in TRANSIENT_STATUS:
                    if attempt == transport_attempts:
                        response.raise_for_status()
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = float(retry_after)
                        except ValueError:
                            delay = min(
                                self.config.transport_backoff_max_seconds,
                                self.config.transport_backoff_base_seconds * (2 ** (attempt - 1)),
                            )
                    else:
                        delay = min(
                            self.config.transport_backoff_max_seconds,
                            self.config.transport_backoff_base_seconds * (2 ** (attempt - 1)),
                        ) + random.uniform(0, 0.25)
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                body = response.json()
                choice = body["choices"][0]
                message = choice.get("message") or {}
                content = message.get("content")
                finish_reason = choice.get("finish_reason")
                reasoning = message.get("reasoning_content") or message.get("reasoning")
                reasoning_chars = len(reasoning) if isinstance(reasoning, str) else None
                if finish_reason == "length" or not isinstance(content, str) or not content.strip():
                    raise IncompleteCompletionError(
                        "model returned no usable final content "
                        f"(finish_reason={finish_reason!r}, content={'null' if content is None else 'truncated/empty'}); "
                        "if finish_reason is 'length', reasoning likely exhausted max_tokens: raise the stage "
                        "output_token_cap, lower reasoning_effort, or reduce batch size",
                        finish_reason=finish_reason,
                        usage=body.get("usage"),
                        reasoning_chars=reasoning_chars,
                        content=content,
                    )
                if input_tokens is None:
                    input_tokens = self.count_chat_tokens(messages)
                return CompletionResult(content, body, input_tokens, max_tokens, finish_reason)
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError, KeyError, ValueError) as exc:
                last_error = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if isinstance(exc, requests.HTTPError) and status is not None and status not in TRANSIENT_STATUS:
                    # e.g. 400 for a request the server rejects (context length); resending cannot help.
                    detail = ""
                    try:
                        detail = exc.response.text[:500]
                    except Exception:
                        pass
                    raise LlmTransportError(f"SGLang rejected request with HTTP {status}: {detail}") from exc
                if attempt == transport_attempts:
                    break
                time.sleep(
                    min(
                        self.config.transport_backoff_max_seconds,
                        self.config.transport_backoff_base_seconds * (2 ** (attempt - 1)),
                    ) + random.uniform(0, 0.25)
                )
        raise LlmTransportError(f"SGLang request failed after {transport_attempts} transport attempts: {last_error}")
