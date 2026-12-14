"""Embedding Gemini (gemini-embedding-001), cache trong DB theo hash(model|text).
Khong co key / loi -> fallback hashing embedding offline (dung cho CI, chat luong ngu nghia thap)."""
import hashlib
import json
import logging
import os
import re
import time

import numpy as np
from openai import OpenAI
from sqlmodel import Session, select

from ..db import EmbeddingCache, engine

EMBED_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EMBED_MODEL = "gemini-embedding-001"
EMBED_API_KEY_ENV = "GEMINI_API_KEY"
LOCAL = "local-hash"
LOCAL_DIM = 512
# Free tier Gemini: 100 text/phut -> gui tung dot, gap 429 thi cho roi thu lai
EMBED_BATCH = int(os.getenv("EMBED_BATCH", "50"))
log = logging.getLogger("uvicorn.error")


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


def _remote_embed(texts: list[str], wait: bool = True) -> np.ndarray:
    key = os.getenv(EMBED_API_KEY_ENV, "")
    if not key:
        raise RuntimeError("no embedding key")
    from openai import RateLimitError
    client = OpenAI(base_url=EMBED_BASE_URL, api_key=key, timeout=60, max_retries=0)
    for attempt in range(3):  # het quota theo ngay thi cho them cung vo ich
        try:
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts)
            return _normalize(np.asarray([d.embedding for d in resp.data], dtype=np.float32))
        except RateLimitError:
            if attempt == 2 or not wait:  # query luc tim kiem: khong cho 61s, de caller fallback
                raise
            log.info("embedding rate-limited, waiting 61s (%d texts)", len(texts))
            time.sleep(61)
    raise RuntimeError("unreachable")


def active_backend() -> str:
    if os.getenv("EMBED_OFFLINE") == "1" or not os.getenv(EMBED_API_KEY_ENV):
        return LOCAL
    return EMBED_MODEL


def embed(texts: list[str], backend: str | None = None, wait: bool = True) -> tuple[np.ndarray, str]:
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
            uniq = list(dict.fromkeys(texts[i] for i in missing))
            try:
                for b in range(0, len(uniq), EMBED_BATCH):  # commit tung dot: restart khong mat tien do
                    part = uniq[b:b + EMBED_BATCH]
                    for t, v in zip(part, _remote_embed(part, wait)):
                        k = hashlib.sha256(f"{be}|{t}".encode()).hexdigest()
                        cached[k] = json.dumps([round(float(x), 6) for x in v])
                        s.merge(EmbeddingCache(key=k, vector=cached[k]))
                    s.commit()
                    if len(uniq) > EMBED_BATCH:
                        log.info("embedded %d/%d", min(b + EMBED_BATCH, len(uniq)), len(uniq))
            except Exception as e:
                log.warning("embedding backend %s failed, falling back: %s", be, str(e)[:300])
                continue
        return np.asarray([json.loads(cached[k]) for k in keys], dtype=np.float32), be
    raise RuntimeError("no embedding backend available")
