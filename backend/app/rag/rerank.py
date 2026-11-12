"""Reranker: cham lai top-N ung vien bang mo hinh doc ca (query, doc) cung luc.

- cross-encoder: BAAI/bge-reranker-base qua sentence-transformers (chay local, can
  `pip install -r requirements-rerank.txt`).
- llm: listwise rerank - LLM nhan danh sach ung vien va tra ve thu tu (dat hon, khong can GPU).
"""
from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, Field

from .. import llm

CE_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder  # import nang -> chi khi can
    return CrossEncoder(CE_MODEL, max_length=512)


def cross_encoder_scores(query: str, docs: list[str]) -> list[float]:
    model = _cross_encoder()
    return [float(s) for s in model.predict([(query, d) for d in docs])]


class Ranking(BaseModel):
    ranking: list[int] = Field(description="candidate numbers, most relevant first")


LLM_RERANK_SYSTEM = """You rank job postings by relevance to a job seeker's search query.
Consider role, seniority, required skills, location/remote constraints in the query.
Return the candidate numbers ordered from most to least relevant. Include every number exactly once."""


def llm_scores(query: str, docs: list[str], model: str | None = None) -> list[float]:
    listing = "\n".join(f"[{i}] {d[:600]}" for i, d in enumerate(docs))
    out = llm.structured(model or llm.default_model("rerank_llm"), LLM_RERANK_SYSTEM,
                         f"QUERY: {query}\n\nCANDIDATES:\n{listing}", Ranking)
    order = [i for i in dict.fromkeys(out.ranking) if 0 <= i < len(docs)]
    order += [i for i in range(len(docs)) if i not in order]  # model bo sot -> giu thu tu cu o cuoi
    scores = [0.0] * len(docs)
    for rank, i in enumerate(order):
        scores[i] = float(len(docs) - rank)
    return scores


def rerank(method: str, query: str, docs: list[str]) -> list[float]:
    if method == "cross-encoder":
        return cross_encoder_scores(query, docs)
    if method == "llm":
        return llm_scores(query, docs)
    raise ValueError(f"unknown reranker {method}")
