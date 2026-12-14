"""Eval truy hoi cho pipeline hybrid (BM25 + vector + RRF) tren du lieu that:
DB cua app + eval/datasets/retrieval_synth.jsonl.

    python eval/run_retrieval.py

Gate chat luong cho CI nam o backend/tests/test_retrieval.py (test_retrieval_quality_gate).
"""
import statistics
import time

from lib.common import EVAL, read_jsonl, setup, write_result

METRICS = ["recall@10", "mrr", "ndcg@10"]


def evaluate(queries: list[dict], k: int = 10) -> dict:
    from app.rag.retriever import RetrievalConfig, get_index
    from lib import metrics as M

    index, cfg = get_index(), RetrievalConfig(k=k)
    rows, lat = [], []
    for q in queries:
        t = time.time()
        ranked = [h["job_id"] for h in index.search(q["query"], cfg)["hits"]]
        lat.append((time.time() - t) * 1000)
        rel = q["relevant"]
        rows.append({"id": q["id"], "query": q["query"], "ranked": ranked,
                     "recall@10": M.recall_at_k(ranked, rel), "mrr": M.mrr(ranked, rel),
                     "ndcg@10": M.ndcg_at_k(ranked, rel)})
    return {**{m: statistics.mean(r[m] for r in rows) for m in METRICS},
            "latency_ms": statistics.median(lat), "per_query": rows}


def main():
    setup("main")
    queries = read_jsonl(EVAL / "datasets" / "retrieval_synth.jsonl")

    from app.rag.retriever import get_index
    stats = get_index().stats()
    r = evaluate(queries)

    table = "\n".join([
        f"Corpus: {stats['jobs']} jobs / {stats['chunks']} chunks · embedding `{stats['embedding_backend']}`"
        f" · {len(queries)} queries", "",
        "| " + " | ".join(METRICS) + " | latency ms |", "|" + "---|" * (len(METRICS) + 1),
        "| " + " | ".join(f"{r[m]:.3f}" for m in METRICS) + f" | {r['latency_ms']:.0f} |",
    ])
    print(table)
    write_result("retrieval", table)


if __name__ == "__main__":
    main()
