"""LLM client tu viet tren SDK OpenAI-compatible (khong dung framework).

- Registry model: doi model chi can doi cau hinh.
- Theo doi usage (token, chi phi, do tre) qua contextvar -> agent dung de tinh ngan sach, trace.
- Structured output: validate bang Pydantic, loi -> gui lai thong bao loi cho model tu sua (retry).
"""
from __future__ import annotations

import json
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

from openai import OpenAI
from pydantic import BaseModel, ValidationError

# Gia USD / 1M token (input, output). Gia tham khao, ghi de bang env <NAME>_PRICE="in,out".
MODELS: dict[str, dict] = {
    "jobpilot-ft": {  # FT_SPACE (HF Space ZeroGPU, llm/serving) hoac server OpenAI-compatible tai FT_BASE_URL
        "gradio_space": os.getenv("FT_SPACE"),
        "base_url": os.getenv("FT_BASE_URL", "http://localhost:8080/v1"),
        "model": "jobpilot-ft",
        "api_key_env": None,
        "price": (0.0, 0.0),
    },
    "groq-gpt-oss": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "api_key_env": "GROQ_API_KEY",
        "price": (0.15, 0.60),
    },
    "groq-gpt-oss-20b": {  # nhanh hon 120b nhieu, du cho tool-calling
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "api_key_env": "GROQ_API_KEY",
        "price": (0.075, 0.30),
    },
    "groq-qwen3": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "qwen/qwen3.8-27b",
        "api_key_env": "GROQ_API_KEY",
        "price": (0.29, 0.59),  # chua kiem tra gia that
    },
    "gemini-flash": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.5-flash",  # 2.0-flash da bi Google ngung (404)
        "api_key_env": "GEMINI_API_KEY",
        "price": (0.30, 2.50),
    },
}


# Task can toc do (agent) mac dinh dung model nhanh
_FAST_TASKS = {"agent"}


def default_model(task: str) -> str:
    fallback = "groq-gpt-oss-20b" if task.lower() in _FAST_TASKS else "groq-gpt-oss"
    return os.getenv(f"{task.upper()}_MODEL", fallback)


def _price(name: str) -> tuple[float, float]:
    env = os.getenv(f"{name.upper().replace('-', '_')}_PRICE")
    if env:
        a, b = env.split(",")
        return float(a), float(b)
    return MODELS[name]["price"]


# ---------------- usage tracking ----------------
@dataclass
class Call:
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost: float
    latency: float


@dataclass
class Usage:
    calls: list[Call] = field(default_factory=list)

    @property
    def tokens(self) -> int:
        return sum(c.prompt_tokens + c.completion_tokens for c in self.calls)

    @property
    def cost(self) -> float:
        return sum(c.cost for c in self.calls)

    @property
    def latency(self) -> float:
        return sum(c.latency for c in self.calls)

    def summary(self) -> dict:
        return {"llm_calls": len(self.calls), "tokens": self.tokens,
                "cost_usd": round(self.cost, 6), "llm_latency_s": round(self.latency, 2)}


_usage: ContextVar[list[Usage]] = ContextVar("llm_usage", default=[])


@contextmanager
def track_usage():
    """Moi lan goi LLM trong khoi `with` duoc ghi vao Usage tra ve (long nhau duoc)."""
    u = Usage()
    token = _usage.set([*_usage.get(), u])
    try:
        yield u
    finally:
        _usage.reset(token)


def _record(call: Call):
    for u in _usage.get():
        u.calls.append(call)


# ---------------- core call ----------------
@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Completion:
    content: str
    tool_calls: list[ToolCall]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency: float = 0.0


def _client(name: str) -> tuple[OpenAI, str]:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    cfg = MODELS[name]
    key = os.getenv(cfg["api_key_env"], "") if cfg["api_key_env"] else ""
    retries = int(os.getenv("LLM_MAX_RETRIES", "2"))  # eval: tang len khi bi gioi han token/phut (Groq free)
    return OpenAI(base_url=cfg["base_url"], api_key=key or "none", timeout=120, max_retries=retries), cfg["model"]


_gradio_clients: dict[str, Any] = {}


def _complete_gradio(name: str, space: str, messages: list[dict], temperature: float) -> Completion:
    """Model tren HF Space Gradio (ZeroGPU): API "/chat"(messages_json, temperature) -> text. Khong ho tro tools."""
    from gradio_client import Client

    if space not in _gradio_clients:
        _gradio_clients[space] = Client(space, hf_token=os.getenv("HF_TOKEN") or None, verbose=False)
    start = time.time()
    text = _gradio_clients[space].predict(json.dumps(messages, ensure_ascii=False), temperature, api_name="/chat")
    latency = time.time() - start
    _record(Call(name, 0, 0, 0.0, latency))  # Space khong tra so token
    return Completion(content=str(text), tool_calls=[], latency=latency)


def complete(name: str, messages: list[dict], tools: list[dict] | None = None,
             temperature: float = 0.2) -> Completion:
    """Diem goi LLM duy nhat cua ca app (test monkeypatch ham nay)."""
    space = MODELS.get(name, {}).get("gradio_space")
    if space:
        return _complete_gradio(name, space, messages, temperature)
    client, model = _client(name)
    kwargs: dict[str, Any] = {"model": model, "temperature": temperature, "messages": messages}
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    start = time.time()
    resp = client.chat.completions.create(**kwargs)
    latency = time.time() - start
    msg = resp.choices[0].message
    pt = getattr(resp.usage, "prompt_tokens", 0) or 0
    ct = getattr(resp.usage, "completion_tokens", 0) or 0
    pin, pout = _price(name)
    _record(Call(name, pt, ct, (pt * pin + ct * pout) / 1e6, latency))
    return Completion(
        content=msg.content or "",
        tool_calls=[ToolCall(c.id, c.function.name, c.function.arguments or "{}") for c in (msg.tool_calls or [])],
        prompt_tokens=pt, completion_tokens=ct, latency=latency,
    )


def chat(name: str, system: str, user: str, temperature: float = 0.2) -> tuple[str, float]:
    c = complete(name, [{"role": "system", "content": system}, {"role": "user", "content": user}],
                 temperature=temperature)
    return c.content, c.latency


def extract_json(text: str) -> Any:
    """Model hay boc JSON trong ```json``` hoac kem chu thua -> lay khoi {...}/[...] ngoai cung."""
    match = re.search(r"\{.*\}|\[.*\]", text, re.DOTALL)
    if not match:
        raise ValueError("Model did not return JSON")
    return json.loads(match.group(0))


def chat_json(name: str, system: str, user: str) -> tuple[dict, float]:
    text, latency = chat(name, system, user, temperature=0)
    return extract_json(text), latency


# ---------------- structured output ----------------
T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    pass


def structured(name: str, system: str, user: str, schema: type[T], retries: int = 2,
               temperature: float = 0.0) -> T:
    """Goi LLM va ep ket qua theo schema Pydantic. Sai JSON/sai schema -> gui loi lai de model sua."""
    schema_txt = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    messages = [
        {"role": "system", "content": f"{system}\n\nReturn ONLY one JSON object matching this JSON schema:\n{schema_txt}"},
        {"role": "user", "content": user},
    ]
    last_err = ""
    for _ in range(retries + 1):
        out = complete(name, messages, temperature=temperature)
        try:
            return schema.model_validate(extract_json(out.content))
        except (ValueError, ValidationError) as e:
            last_err = str(e)[:1500]
            messages += [
                {"role": "assistant", "content": out.content},
                {"role": "user", "content": f"Your output was invalid:\n{last_err}\nReturn the corrected JSON only."},
            ]
    raise StructuredOutputError(f"{schema.__name__}: {last_err}")
