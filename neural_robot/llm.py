"""The teacher LLM.

``OpenAICompatibleLLM`` talks to any server with the standard
``/v1/chat/completions`` API: Ollama on your PC, vLLM or Ollama on Kaggle
(through a tunnel), or a cloud model. Switching is just a different
``--base-url`` / ``--model``.

``MockLLM`` replays hand-written rewards (good, bad and broken ones). It
exists to test the pipeline without a model; its results are NOT evidence
that the method works.
"""

from __future__ import annotations

import random
from typing import Protocol

import requests

from . import mock_rewards

Message = dict[str, str]


class LLM(Protocol):
    name: str

    def generate(self, messages: list[Message], temperature: float = 0.8) -> str: ...

    def release(self) -> None:
        """Free GPU memory before training (no-op unless supported)."""


class OpenAICompatibleLLM:
    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5-coder:7b",
        api_key: str | None = None,
        timeout_s: float = 600,
        unload_ollama: bool = False,
        max_tokens: int = 2048,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.name = f"openai-compatible:{model}"
        self.timeout_s = timeout_s
        self.unload_ollama = unload_ollama
        self.max_tokens = max_tokens
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def generate(self, messages: list[Message], temperature: float = 0.8) -> str:
        resp = requests.post(
            f"{self.base_url}/chat/completions",
            headers=self.headers,
            json={
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def release(self) -> None:
        """Ask Ollama to unload the model so the GPU is free for training (8 GB cards)."""
        if not self.unload_ollama:
            return
        root = self.base_url.removesuffix("/v1")
        try:
            requests.post(f"{root}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=30)
        except requests.RequestException:
            pass  # best effort: training still works, just with less free memory


class MockLLM:
    """Deterministic stand-in that cycles through a pool of example replies."""

    name = "mock"

    def __init__(self, task_name: str, seed: int = 0):
        self.task_name = task_name
        self.pool = mock_rewards.pool_for(task_name)
        self.rng = random.Random(seed)
        self.order = list(range(len(self.pool)))
        self.rng.shuffle(self.order)
        self.calls = 0

    def generate(self, messages: list[Message], temperature: float = 0.8) -> str:
        last = messages[-1]["content"]
        if last.startswith(mock_rewards.FIX_REQUEST_MARKER):
            # pretend to repair: return a valid reward
            return mock_rewards.wrap(mock_rewards.FIXED_REPLY[self.task_name])
        reply = self.pool[self.order[self.calls % len(self.pool)]]
        self.calls += 1
        return mock_rewards.wrap(reply)

    def release(self) -> None:
        pass
