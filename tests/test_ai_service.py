"""What is sent to each AI provider, and what is read back.

No test here reaches a provider. The replies are shaped like the ones their
documentation gives for current models, which think before they answer.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from src import ai_service
from src.ai_service import PROVIDERS, AIRequestError, chat_completion

_real_client = httpx.AsyncClient
KEY = "secret-key-value"
ASK = [{"role": "user", "content": "hi"}]

REPLIES = {
    "openai": {"choices": [{"message": {"content": "answer"}}]},
    "mistral": {"choices": [{"message": {"content": [
        {"type": "thinking", "thinking": [{"type": "text", "text": "hmm"}]},
        {"type": "text", "text": "answer"}]}}]},
    "anthropic": {"stop_reason": "end_turn", "content": [
        {"type": "thinking", "thinking": "", "signature": "x"},
        {"type": "text", "text": "answer"}]},
    "google": {"candidates": [{"content": {"parts": [
        {"text": "hmm", "thought": True}, {"text": "answer"}]}}]},
}


@pytest.fixture
def provider_replies(monkeypatch):
    sent = []

    def install(status, body):
        def handle(request):
            sent.append(request)
            return httpx.Response(status, json=body)

        monkeypatch.setattr(ai_service.httpx, "AsyncClient",
                            lambda **kw: _real_client(transport=httpx.MockTransport(handle), **kw))
        return sent

    return install


def _ask(provider):
    model = PROVIDERS[provider]["default_model"]
    return asyncio.run(chat_completion(provider, model, KEY, ASK, "system"))


@pytest.mark.parametrize("provider", REPLIES)
def test_the_answer_is_found_behind_the_thinking(provider, provider_replies):
    sent = provider_replies(200, REPLIES[provider])
    assert _ask(provider) == "answer"
    # Current models answer a temperature with an error.
    assert "temperature" not in json.dumps(json.loads(sent[0].content))
    assert KEY not in str(sent[0].url)


@pytest.mark.parametrize("provider", REPLIES)
def test_a_failure_says_why_and_never_shows_the_key(provider, provider_replies):
    provider_replies(404, {"error": {"message": "no such model"}})
    with pytest.raises(AIRequestError) as exc:
        _ask(provider)
    assert "no such model" in str(exc.value) and "AI settings" in str(exc.value)
    assert KEY not in str(exc.value)


def test_a_refusal_and_an_empty_reply_are_explained(provider_replies):
    provider_replies(200, {"stop_reason": "refusal", "content": []})
    with pytest.raises(AIRequestError, match="declined"):
        _ask("anthropic")
    provider_replies(200, {"candidates": [{"finishReason": "MAX_TOKENS"}]})
    with pytest.raises(AIRequestError, match="no answer"):
        _ask("google")


@pytest.mark.parametrize("provider", PROVIDERS)
def test_every_offered_model_is_labelled_and_the_default_is_offered(provider):
    entry = PROVIDERS[provider]
    assert entry["default_model"] in entry["models"]
    assert set(entry["tiers"]) == set(entry["models"])
