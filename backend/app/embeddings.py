"""Embedding qua API tuong thich OpenAI (mac dinh Gemini), co cache trong DB.
Neu khong co API key / goi loi -> fallback embedding bam (hashing) chay offline,
kem ngu nghia hon nhung giup app van chay duoc."""
import hashlib
import json
import math
import os
import re

from openai import OpenAI
from sqlmodel import Session

from .db import EmbeddingCache, engine

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_API_KEY_ENV = os.getenv("EMBED_API_KEY_ENV", "GEMINI_API_KEY")
LOCAL_DIM = 512


def _local_embed(text: str) -> list[float]:
    vec = [0.0] * LOCAL_DIM
    words = re.findall(r"[a-zA-Z0-9+#.]+", text.lower())
    grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    for g in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        vec[h % LOCAL_DIM] += 1.0 if (h >> 9) & 1 else -1.0
    return _normalize(vec)


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))  # vector da chuan hoa


def _remote_embed(texts: list[str]) -> list[list[float]]:
    key = os.getenv(EMBED_API_KEY_ENV, "")
    if not key:
        raise RuntimeError("no embedding key")
    client = OpenAI(base_url=EMBED_BASE_URL, api_key=key, timeout=60)
    out = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 64])
        out.extend(_normalize(d.embedding) for d in resp.data)
    return out


def embed(texts: list[str]) -> tuple[list[list[float]], str]:
    """Tra ve (vectors, backend). Ca batch dung chung 1 backend de vector cung khong gian."""
    for backend in (EMBED_MODEL, "local-hash"):
        keys = [hashlib.sha256(f"{backend}|{t}".encode()).hexdigest() for t in texts]
        with Session(engine) as s:
            cached = {k: json.loads(row.vector) for k in set(keys)
                      if (row := s.get(EmbeddingCache, k))}
            missing = [i for i, k in enumerate(keys) if k not in cached]
            if missing:
                todo = [texts[i] for i in missing]
                try:
                    vecs = _remote_embed(todo) if backend != "local-hash" else [_local_embed(t) for t in todo]
                except Exception:
                    continue  # thu backend tiep theo
                for i, v in zip(missing, vecs):
                    cached[keys[i]] = v
                    s.merge(EmbeddingCache(key=keys[i], vector=json.dumps(v)))
                s.commit()
        return [cached[k] for k in keys], backend
    raise RuntimeError("unreachable")
