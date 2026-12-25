"""Tests of the vLLM server with a stand-in for the engine, which needs a GPU."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ludwig import serve_vllm
from ludwig.utils import serving_limits


class Engine:
    """Repeats the prompts, and fails if two threads use it at the same time, which vLLM does not support."""

    def __init__(self, **_):
        self._in_use = threading.Lock()

    def generate(self, prompts, sampling_params):
        assert self._in_use.acquire(blocking=False)
        time.sleep(0.02)
        self._in_use.release()
        return [
            SimpleNamespace(outputs=[SimpleNamespace(text=prompt, token_ids=[1])], prompt_token_ids=[1])
            for prompt in prompts
        ]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=Engine, SamplingParams=dict))
    with TestClient(serve_vllm.create_vllm_app("unused")) as client:
        yield client


def test_completions(client):
    response = client.post("/v1/completions", json={"prompt": ["a", "b"]})
    assert [choice["text"] for choice in response.json()["choices"]] == ["a", "b"]
    response = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert response.json()["choices"][0]["message"]["content"] == "User: hi\nAssistant:"


def test_simultaneous_requests_take_turns(client):
    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(lambda _: client.post("/v1/completions", json={"prompt": "a"}), range(4)))
    assert [response.status_code for response in responses] == [200] * 4


@pytest.mark.parametrize(
    "body",
    [
        {"prompt": []},
        {"prompt": ["a"] * 257},
        {"prompt": "a", "max_tokens": 0},
        {"prompt": "a", "max_tokens": 10**9},
        {"prompt": "a", "stop": ["b"] * 17},
    ],
)
def test_invalid_requests_are_rejected(client, body):
    assert client.post("/v1/completions", json=body).status_code == 422


def test_too_large_requests_are_rejected(client, monkeypatch):
    monkeypatch.setattr(serving_limits, "MAX_REQUEST_BYTES", 32)
    assert client.post("/v1/completions", json={"prompt": "a" * 64}).status_code == 413


def test_generated_tokens_of_a_request_are_limited(client):
    """One request could otherwise keep the engine busy for hours, also after its deadline."""
    max_tokens = serve_vllm.MAX_GENERATED_TOKENS
    num_prompts = serve_vllm.MAX_REQUEST_GENERATED_TOKENS // max_tokens
    body = {"prompt": ["a"] * num_prompts, "max_tokens": max_tokens}
    assert client.post("/v1/completions", json=body).status_code == 200
    body["prompt"].append("a")
    assert client.post("/v1/completions", json=body).status_code == 413
    chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": max_tokens + 1}
    assert client.post("/v1/chat/completions", json=chat).status_code == 422
