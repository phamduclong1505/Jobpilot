"""Pipeline truy hoi tin tuyen dung, moi buoc bat/tat duoc qua RetrievalConfig (phuc vu ablation):

query --(rewrite / multi-query)--> [q1..qn] --+--> BM25 (chunk)   --+
                       \\--(HyDE)--> doc gia -+--> vector (chunk) --+--> RRF --> loc metadata
                                                                        --> gom chunk -> job --> rerank --> top-k
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

import numpy as np
from sqlmodel import Session, select

from ..db import IS_POSTGRES, Chunk, Job, engine
from . import query as qx
from .bm25 import BM25
from .embeddings import embed
from .fusion import rrf
from .rerank import rerank as rerank_fn
from .vectorstore import NumpyStore, PgVectorStore


@dataclass
class RetrievalConfig:
    mode: Literal["bm25", "vector", "hybrid"] = "hybrid"
    rerank: Literal["none", "cross-encoder", "llm"] = "none"
    rewrite: bool = False
    multi_query: bool = False
    hyde: bool = False
    k: int = 10
    candidates: int = 30  # so job dua vao reranker
    chunk_k: int = 100  # so chunk moi retriever lay ra
    filters: dict = field(default_factory=dict)  # {remote, seniority: [...], location}

    def label(self) -> str:
        parts = [self.mode]
        parts += [n for n in ("rewrite", "multi_query", "hyde") if getattr(self, n)]
        if self.rerank != "none":
            parts.append(f"rerank:{self.rerank}")
        return "+".join(parts)


class Index:
    def __init__(self):
        t = time.time()
        with Session(engine) as s:
            self.jobs: dict[str, Job] = {j.id: j for j in s.exec(select(Job)).all()}
            self.chunks: list[Chunk] = list(s.exec(select(Chunk).order_by(Chunk.job_id, Chunk.ord)).all())
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.ctx for c in self.chunks])
        self.backend = "none"
        self.store: NumpyStore | PgVectorStore = NumpyStore()
        if self.chunks:
            ids = [c.id for c in self.chunks]
            vecs, self.backend = embed([c.ctx for c in self.chunks])
            if IS_POSTGRES:
                self.store = PgVectorStore(vecs.shape[1])
            self.store.build(ids, vecs)
        self.build_seconds = round(time.time() - t, 2)

    def stats(self) -> dict:
        by_src: dict[str, int] = {}
        for j in self.jobs.values():
            by_src[j.source] = by_src.get(j.source, 0) + 1
        return {"jobs": len(self.jobs), "chunks": len(self.chunks), "embedding_backend": self.backend,
                "vector_store": type(self.store).__name__, "sources": by_src,
                "build_seconds": self.build_seconds}

    # ---------- buoc nho ----------
    def allowed_chunks(self, f: dict) -> set[int] | None:
        if not f or not any(v not in (None, [], "") for v in f.values()):
            return None
        ok_jobs = {jid for jid, j in self.jobs.items() if _passes(j, f)}
        return {c.id for c in self.chunks if c.job_id in ok_jobs}

    def bm25_rank(self, q: str, k: int, allowed) -> list[int]:
        pos = None if allowed is None else {i for i, c in enumerate(self.chunks) if c.id in allowed}
        return [self.chunks[i].id for i, _ in self.bm25.search(q, k, pos)]

    def vector_rank(self, texts: list[str], k: int, allowed) -> list[list[int]]:
        if not self.chunks:
            return [[] for _ in texts]
        qv, _ = embed(texts, backend=self.backend)  # cung khong gian voi index
        return [[cid for cid, _ in self.store.search(v, k, allowed)] for v in qv]

    def job_text(self, jid: str, chunk_ids: list[int]) -> str:
        j = self.jobs[jid]
        body = " ".join(self.by_id[c].text for c in chunk_ids[:3])
        return f"{j.title} @ {j.company} ({j.location}). Tags: {', '.join(json.loads(j.tags))}. {body}"

    # ---------- pipeline ----------
    def search(self, query: str, cfg: RetrievalConfig | None = None) -> dict:
        cfg = cfg or RetrievalConfig()
        timings: dict[str, float] = {}
        debug: dict = {"config": asdict(cfg), "label": cfg.label()}
        tick = time.time()

        def lap(name):
            nonlocal tick
            now = time.time()
            timings[name] = round((now - tick) * 1000, 1)
            tick = now

        queries, filters = [query], dict(cfg.filters or {})
        if cfg.rewrite or cfg.multi_query:
            rw = qx.rewrite(query)
            queries = [rw.query] if cfg.rewrite else [query]
            if cfg.multi_query:
                queries += rw.alternatives[:3] + ([query] if cfg.rewrite else [])
            if cfg.rewrite:  # bo loc nguoi dung truyen vao duoc uu tien
                for k, v in rw.filters.model_dump().items():
                    if v not in (None, []) and filters.get(k) in (None, [], ""):
                        filters[k] = v
            lap("rewrite")
        debug.update(queries=queries, filters=filters)

        hyde_doc = None
        if cfg.hyde and cfg.mode != "bm25":
            hyde_doc = qx.hyde(query)
            debug["hyde"] = hyde_doc
            lap("hyde")

        allowed = self.allowed_chunks(filters)
        k = max(1, cfg.chunk_k)
        rankings: list[list[int]] = []
        if cfg.mode in ("bm25", "hybrid"):
            rankings += [self.bm25_rank(q, k, allowed) for q in queries]
            lap("bm25")
        if cfg.mode in ("vector", "hybrid"):
            rankings += self.vector_rank(queries + ([hyde_doc] if hyde_doc else []), k, allowed)
            lap("vector")

        fused = rrf(rankings) if len(rankings) > 1 else [(c, 1.0 / (61 + r)) for r, c in enumerate(rankings[0] if rankings else [])]
        # gom chunk -> job: diem job = chunk tot nhat + 0.5 * chunk tot thu hai
        per_job: dict[str, list[tuple[int, float]]] = {}
        for cid, sc in fused:
            per_job.setdefault(self.by_id[cid].job_id, []).append((cid, sc))
        ranked = sorted(per_job.items(), key=lambda kv: -(kv[1][0][1] + 0.5 * (kv[1][1][1] if len(kv[1]) > 1 else 0)))
        lap("fuse")

        cands = ranked[: max(cfg.k, cfg.candidates)]
        scores = [v[0][1] + 0.5 * (v[1][1] if len(v) > 1 else 0) for _, v in cands]
        if cfg.rerank != "none" and cands:
            docs = [self.job_text(jid, [c for c, _ in v]) for jid, v in cands]
            scores = rerank_fn(cfg.rerank, query, docs)
            order = sorted(range(len(cands)), key=lambda i: -scores[i])
            cands, scores = [cands[i] for i in order], [scores[i] for i in order]
            lap("rerank")

        hits = []
        for (jid, chs), sc in list(zip(cands, scores))[: cfg.k]:
            j = self.jobs[jid]
            hits.append({
                "job_id": jid, "title": j.title, "company": j.company, "location": j.location,
                "remote": j.remote, "seniority": j.seniority, "url": j.url, "source": j.source,
                "tags": json.loads(j.tags), "score": round(float(sc), 5),
                "chunks": [{"id": c, "section": self.by_id[c].section, "text": self.by_id[c].text}
                           for c, _ in chs[:3]],
            })
        debug["timings_ms"] = timings
        debug["n_rankings"] = len(rankings)
        return {"hits": hits, "debug": debug}


def _passes(j: Job, f: dict) -> bool:
    if f.get("remote") is True and not j.remote:
        return False
    sen = f.get("seniority")
    if sen and j.seniority and j.seniority not in sen:
        return False
    loc = (f.get("location") or "").strip().lower()
    if loc and loc not in j.location.lower() and not j.remote:
        return False
    return True


_index: Index | None = None
_lock = threading.Lock()


def get_index() -> Index:
    global _index
    with _lock:
        if _index is None:
            _index = Index()
        return _index


def invalidate():
    global _index
    with _lock:
        _index = None


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b.T
