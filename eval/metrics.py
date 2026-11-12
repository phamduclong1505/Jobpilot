"""Metric truy hoi (graded relevance: 2 = rat lien quan, 1 = lien quan mot phan) + thong ke judge."""
import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    rel = {d for d, g in relevant.items() if g > 0}
    return len(rel & set(ranked[:k])) / len(rel) if rel else 0.0


def hit_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    return float(any(relevant.get(d, 0) > 0 for d in ranked[:k]))


def mrr(ranked: Sequence[str], relevant: dict[str, int]) -> float:
    for i, d in enumerate(ranked, 1):
        if relevant.get(d, 0) > 0:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: dict[str, int], k: int) -> float:
    dcg = sum((2 ** relevant.get(d, 0) - 1) / math.log2(i + 1) for i, d in enumerate(ranked[:k], 1))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def percentile(xs: Sequence[float], p: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    i = (len(s) - 1) * p
    lo, hi = math.floor(i), math.ceil(i)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float:
    """Do dong thuan giua judge va nguoi, da tru phan trung hop ngau nhien."""
    n = len(a)
    if n == 0:
        return 0.0
    labels = set(a) | set(b)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((list(a).count(lbl) / n) * (list(b).count(lbl) / n) for lbl in labels)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
