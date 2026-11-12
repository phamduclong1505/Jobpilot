"""Vector store: 2 backend cung interface.

- NumpyStore: brute-force cosine bang 1 phep nhan ma tran (chinh xac 100%, du nhanh toi ~100k chunk).
- PgVectorStore: Postgres + pgvector, SQL thuan (khong ORM/framework), index HNSW cho ANN.
"""
from __future__ import annotations

import numpy as np
from sqlalchemy import text

from ..db import engine


class NumpyStore:
    def __init__(self):
        self.ids: list[int] = []
        self.matrix = np.zeros((0, 0), dtype=np.float32)

    def build(self, ids: list[int], vectors: np.ndarray):
        self.ids, self.matrix = list(ids), vectors.astype(np.float32)

    def search(self, qvec: np.ndarray, k: int = 50, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        if not self.ids:
            return []
        sims = self.matrix @ qvec.astype(np.float32)
        if allowed is not None:
            mask = np.fromiter((i in allowed for i in self.ids), dtype=bool, count=len(self.ids))
            sims = np.where(mask, sims, -np.inf)
        k = min(k, len(self.ids))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top if np.isfinite(sims[i])]


class PgVectorStore:
    """Bang rieng chunk_vec(chunk_id, embedding vector(d)); cosine distance `<=>`, HNSW index."""

    def __init__(self, dim: int, table: str = "chunk_vec"):
        self.dim, self.table = dim, table

    def build(self, ids: list[int], vectors: np.ndarray):
        with engine.begin() as c:
            c.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            c.execute(text(f"CREATE TABLE IF NOT EXISTS {self.table} "
                           f"(chunk_id INTEGER PRIMARY KEY, embedding vector({self.dim}))"))
            existing = {r[0] for r in c.execute(text(f"SELECT chunk_id FROM {self.table}"))}
            rows = [{"id": i, "v": _lit(v)} for i, v in zip(ids, vectors) if i not in existing]
            if rows:
                c.execute(text(f"INSERT INTO {self.table} (chunk_id, embedding) VALUES (:id, CAST(:v AS vector))"),
                          rows)
            c.execute(text(f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
                           "USING hnsw (embedding vector_cosine_ops)"))

    def search(self, qvec: np.ndarray, k: int = 50, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        sql = (f"SELECT chunk_id, 1 - (embedding <=> CAST(:q AS vector)) AS sim FROM {self.table} "
               + ("WHERE chunk_id = ANY(:allowed) " if allowed is not None else "")
               + "ORDER BY embedding <=> CAST(:q AS vector) LIMIT :k")
        params = {"q": _lit(qvec), "k": k}
        if allowed is not None:
            params["allowed"] = list(allowed)
        with engine.connect() as c:
            return [(int(r[0]), float(r[1])) for r in c.execute(text(sql), params)]


def _lit(v: np.ndarray) -> str:
    return "[" + ",".join(f"{float(x):.6f}" for x in v) + "]"
