"""Reciprocal Rank Fusion (Cormack et al., 2009): score(d) = sum_r w_r / (k + rank_r(d)).
Chi dung thu hang nen khong can chuan hoa diem BM25 (khong bi chan) va cosine ([-1, 1])."""
from collections.abc import Hashable, Sequence


def rrf(rankings: Sequence[Sequence[Hashable]], k: int = 60,
        weights: Sequence[float] | None = None) -> list[tuple[Hashable, float]]:
    weights = weights or [1.0] * len(rankings)
    scores: dict[Hashable, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + w / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])
