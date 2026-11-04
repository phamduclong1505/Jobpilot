"""Registry model: moi model chi la (base_url, model, api_key) cua mot API tuong thich OpenAI.
Doi giua model fine-tune va model API chi can sua cau hinh, khong sua code."""
import json
import os
import re
import time

from openai import OpenAI

MODELS = {
    "jobpilot-ft": {
        "base_url": os.getenv("FT_BASE_URL", "http://localhost:8080/v1"),
        "model": "jobpilot-ft",
        "api_key_env": None,
    },
    "groq-llama": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "api_key_env": "GROQ_API_KEY",
    },
    "gemini-flash": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
        "api_key_env": "GEMINI_API_KEY",
    },
}


def _client(name: str) -> tuple[OpenAI, str]:
    if name not in MODELS:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODELS)}")
    cfg = MODELS[name]
    key = os.getenv(cfg["api_key_env"], "") if cfg["api_key_env"] else ""
    return OpenAI(base_url=cfg["base_url"], api_key=key or "none", timeout=120), cfg["model"]


def chat(name: str, system: str, user: str, temperature: float = 0.2) -> tuple[str, float]:
    client, model = _client(name)
    start = time.time()
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    )
    return resp.choices[0].message.content or "", time.time() - start


def extract_json(text: str) -> dict:
    """Model nho hay boc JSON trong ```json``` hoac kem chu thua, nen lay khoi {...} ngoai cung."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("Model did not return JSON")
    return json.loads(match.group(0))


def chat_json(name: str, system: str, user: str) -> tuple[dict, float]:
    text, latency = chat(name, system, user, temperature=0)
    return extract_json(text), latency
