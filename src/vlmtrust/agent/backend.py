"""Chat backends. Messages use an internal format; images are referenced, encoded only at send time.

Internal message: {"role": "system"|"user"|"assistant", "content": str | [parts]}
  part: {"type": "text", "text": str} | {"type": "image", "ref": str}
Image refs resolve through an ImageStore (path-backed or in-memory crops).
"""
from __future__ import annotations

import base64
import io
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from PIL import Image

# Server messages for "prompt + max_tokens does not fit the context" (vLLM, our HF server, OpenAI-style APIs)
_CONTEXT_MSG = re.compile(r"context length|maximum model length|max_model_len|too long to fit", re.I)


class ContextOverflow(Exception):
    """The episode's context no longer fits the model (HTTP 400 with a context-length message).
    Deterministic at temperature 0, so it is an episode outcome (recorded, D-22), never retried."""


@dataclass
class Completion:
    text: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None
    latency_s: float = 0.0
    model: Optional[str] = None
    error: Optional[str] = None


class ImageStore:
    def __init__(self) -> None:
        self._imgs: dict[str, Image.Image] = {}
        self._b64: dict[str, str] = {}

    def add(self, ref: str, img: Image.Image) -> str:
        self._imgs[ref] = img
        return ref

    def data_url(self, ref: str) -> str:
        if ref not in self._b64:
            buf = io.BytesIO()
            self._imgs[ref].save(buf, format="PNG")
            self._b64[ref] = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{self._b64[ref]}"


def to_openai(messages: list[dict], store: ImageStore) -> list[dict]:
    out = []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        parts = []
        for p in c:
            if p["type"] == "text":
                parts.append({"type": "text", "text": p["text"]})
            else:
                parts.append({"type": "image_url", "image_url": {"url": store.data_url(p["ref"])}})
        out.append({"role": m["role"], "content": parts})
    return out


class OpenAIBackend:
    """OpenAI-compatible endpoint: local vLLM server or OpenRouter."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", temperature: float = 0.0,
                 seed: Optional[int] = 0, max_tokens: int = 1024, timeout: float = 600.0, extra_body: Optional[dict] = None):
        from openai import AsyncOpenAI

        self.client = AsyncOpenAI(base_url=base_url, api_key=api_key, timeout=timeout)
        self.model = model
        self.temperature = temperature
        self.seed = seed
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}

    async def complete(self, messages: list[dict], store: ImageStore, stop: Optional[list[str]] = None) -> Completion:
        import openai

        t0 = time.perf_counter()
        try:
            resp = await self.client.chat.completions.create(
                model=self.model,
                messages=to_openai(messages, store),
                temperature=self.temperature,
                seed=self.seed,
                max_tokens=self.max_tokens,
                stop=stop,
                extra_body=self.extra_body or None,
            )
        except openai.BadRequestError as e:
            # only a context-length 400 is an episode outcome; any other 400 is a bug and must surface as an error
            if _CONTEXT_MSG.search(str(e)):
                raise ContextOverflow(str(e)) from e
            raise
        ch = resp.choices[0]
        u = resp.usage
        return Completion(
            text=ch.message.content or "",
            prompt_tokens=getattr(u, "prompt_tokens", None),
            completion_tokens=getattr(u, "completion_tokens", None),
            finish_reason=ch.finish_reason,
            latency_s=time.perf_counter() - t0,
            model=resp.model,
        )


@dataclass
class ScriptedBackend:
    """Test double: replies come from a function of (messages, call_index) or a fixed list.
    A reply that is an Exception instance is raised instead (simulates server errors)."""

    replies: list | Callable[[list[dict], int], str] = field(default_factory=list)
    calls: list[list[dict]] = field(default_factory=list)
    model: str = "scripted"

    async def complete(self, messages: list[dict], store: ImageStore, stop: Optional[list[str]] = None) -> Completion:
        i = len(self.calls)
        self.calls.append([dict(m) for m in messages])
        text = self.replies(messages, i) if callable(self.replies) else self.replies[i]
        if isinstance(text, Exception):
            raise text
        if stop:
            for s in stop:
                if s in text:
                    text = text[: text.index(s)]
        return Completion(text=text, prompt_tokens=100, completion_tokens=20, finish_reason="stop", latency_s=0.0, model=self.model)
