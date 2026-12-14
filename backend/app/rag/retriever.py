"""Pipeline truy hoi tin tuyen dung (1 pipeline co dinh, tot nhat theo eval/results/retrieval/summary.md):

query --+--> BM25 (chunk)   --+
        +--> vector (chunk) --+--> RRF --> loc metadata --> gom chunk -> job --> top-k
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field

from sqlmodel import Session, select

from ..db import IS_POSTGRES, Chunk, Job, engine
from .bm25 import BM25
from .embeddings import embed
from .fusion import rrf
from .vectorstore import NumpyStore, PgVectorStore


@dataclass
class RetrievalConfig:
    k: int = 10
    chunk_k: int = 100  # so chunk moi retriever lay ra
    filters: dict = field(default_factory=dict)  # {remote, seniority: [...], location}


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
            # het quota -> fallback ngay, khong chan 2 phut luc dung index
            vecs, self.backend = embed([c.ctx for c in self.chunks], wait=False)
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
        try:  # cung khong gian voi index; bi gioi han/loi -> bo qua vector, chi dung BM25
            qv, _ = embed(texts, backend=self.backend, wait=False)
        except Exception:
            return [[] for _ in texts]
        return [[cid for cid, _ in self.store.search(v, k, allowed)] for v in qv]

    # ---------- pipeline ----------
    def search(self, query: str, cfg: RetrievalConfig | None = None) -> dict:
        cfg = cfg or RetrievalConfig()
        timings: dict[str, float] = {}
        debug: dict = {"config": asdict(cfg)}
        tick = time.time()

        def lap(name):
            nonlocal tick
            now = time.time()
            timings[name] = round((now - tick) * 1000, 1)
            tick = now

        filters = dict(cfg.filters or {})
        debug["filters"] = filters
        allowed = self.allowed_chunks(filters)
        k = max(1, cfg.chunk_k)
        rankings = [self.bm25_rank(query, k, allowed)]
        lap("bm25")
        rankings += self.vector_rank([query], k, allowed)
        lap("vector")

        # gom chunk -> job: diem job = chunk tot nhat + 0.5 * chunk tot thu hai
        per_job: dict[str, list[tuple[int, float]]] = {}
        for cid, sc in rrf(rankings):
            per_job.setdefault(self.by_id[cid].job_id, []).append((cid, sc))
        score = lambda v: v[0][1] + 0.5 * (v[1][1] if len(v) > 1 else 0)  # noqa: E731
        cands = sorted(per_job.items(), key=lambda kv: -score(kv[1]))[: cfg.k]
        scores = [score(v) for _, v in cands]
        lap("fuse")

        hits = []
        for (jid, chs), sc in zip(cands, scores):
            j = self.jobs[jid]
            hits.append({
                "job_id": jid, "title": j.title, "company": j.company, "location": j.location,
                "remote": j.remote, "seniority": j.seniority, "url": j.url, "source": j.source,
                "tags": json.loads(j.tags), "score": round(float(sc), 5),
                "chunks": [{"id": c, "section": self.by_id[c].section, "text": self.by_id[c].text}
                           for c, _ in chs[:3]],
            })
        debug["timings_ms"] = timings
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
