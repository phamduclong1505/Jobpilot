"""Embedding qua API OpenAI-compatible (mac dinh Gemini), cache trong DB theo hash(model|text).
Khong co key / loi -> fallback hashing embedding offline (dung cho CI, chat luong ngu nghia thap)."""
import hashlib
import json
import os
import re

import numpy as np
from openai import OpenAI
from sqlmodel import Session, select

from ..db import EmbeddingCache, engine

EMBED_BASE_URL = os.getenv("EMBED_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "gemini-embedding-001")
EMBED_API_KEY_ENV = os.getenv("EMBED_API_KEY_ENV", "GEMINI_API_KEY")
LOCAL = "local-hash"
LOCAL_DIM = 512


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(n == 0, 1.0, n)


def _local_embed(texts: list[str]) -> np.ndarray:
    out = np.zeros((len(texts), LOCAL_DIM), dtype=np.float32)
    for r, text in enumerate(texts):
        words = re.findall(r"[a-z0-9+#.]+", text.lower())
        for g in words + [f"{a}_{b}" for a, b in zip(words, words[1:])]:
            h = int(hashlib.md5(g.encode()).hexdigest(), 16)
            out[r, h % LOCAL_DIM] += 1.0 if (h >> 9) & 1 else -1.0
    return _normalize(out)


def _remote_embed(texts: list[str]) -> np.ndarray:
    key = os.getenv(EMBED_API_KEY_ENV, "")
    if not key:
        raise RuntimeError("no embedding key")
    client = OpenAI(base_url=EMBED_BASE_URL, api_key=key, timeout=60, max_retries=3)
    out = []
    for i in range(0, len(texts), 64):
        resp = client.embeddings.create(model=EMBED_MODEL, input=texts[i:i + 64])
        out.extend(d.embedding for d in resp.data)
    return _normalize(np.asarray(out, dtype=np.float32))


def active_backend() -> str:
    if os.getenv("EMBED_OFFLINE") == "1" or not os.getenv(EMBED_API_KEY_ENV):
        return LOCAL
    return EMBED_MODEL


def embed(texts: list[str], backend: str | None = None) -> tuple[np.ndarray, str]:
    """Tra ve (ma tran [n, d] da chuan hoa, backend). Ca batch dung chung 1 backend."""
    backends = [backend] if backend else list(dict.fromkeys([active_backend(), LOCAL]))
    for be in backends:
        if be == LOCAL:  # re, khong can cache
            return _local_embed(texts), LOCAL
        keys = [hashlib.sha256(f"{be}|{t}".encode()).hexdigest() for t in texts]
        with Session(engine) as s:
            uniq_keys, cached = list(set(keys)), {}
            for i in range(0, len(uniq_keys), 500):
                part = uniq_keys[i:i + 500]
                cached.update({r.key: r.vector for r in
                               s.exec(select(EmbeddingCache).where(EmbeddingCache.key.in_(part)))})
            missing = list(dict.fromkeys(i for i, k in enumerate(keys) if k not in cached))
            if missing:
                uniq = list(dict.fromkeys(texts[i] for i in missing))
                try:
                    vecs = _remote_embed(uniq)
                except Exception:
                    continue
                by_text = dict(zip(uniq, vecs))
                for i in missing:
                    if keys[i] not in cached:
                        cached[keys[i]] = json.dumps([round(float(x), 6) for x in by_text[texts[i]]])
                        s.merge(EmbeddingCache(key=keys[i], vector=cached[keys[i]]))
                s.commit()
        return np.asarray([json.loads(cached[k]) for k in keys], dtype=np.float32), be
    raise RuntimeError("no embedding backend available")
