"""Metric truy hoi. relevant = {job_id: muc do}, 2 = rat lien quan, 1 = lien quan mot phan."""
import math


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """Ti le job lien quan lot vao top-k."""
    return len(set(relevant) & set(ranked[:k])) / len(relevant) if relevant else 0.0


def mrr(ranked: list[str], relevant: dict[str, int]) -> float:
    """1 / vi tri cua job lien quan dau tien."""
    return next((1 / i for i, d in enumerate(ranked, 1) if d in relevant), 0.0)


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    """Chat luong thu tu top-k: job cang lien quan xep cang cao thi diem cang gan 1."""
    def dcg(gains):
        return sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(gains, 1))
    ideal = dcg(sorted(relevant.values(), reverse=True)[:k])
    return dcg([relevant.get(d, 0) for d in ranked[:k]]) / ideal if ideal else 0.0
