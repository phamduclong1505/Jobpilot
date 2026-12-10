"""Eval truy hoi cho pipeline hybrid (BM25 + vector + RRF). Hai che do:

    python eval/run_retrieval.py        # du lieu that: DB cua app + eval/datasets/retrieval_synth.jsonl
    python eval/run_retrieval.py --ci   # CI: fixtures, embedding offline, fail neu duoi nguong
"""
import argparse
import statistics
import sys
import time

from lib.common import EVAL, FIXTURES, read_jsonl, setup, write_result

METRICS = ["recall@10", "mrr", "ndcg@10"]
CI_GATES = {"ndcg@10": 0.90, "recall@10": 0.95}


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
    p = argparse.ArgumentParser()
    p.add_argument("--ci", action="store_true", help="fixtures + embedding offline + nguong chat luong")
    ci = p.parse_args().ci

    if ci:
        setup("fixtures", offline=True)
        queries, variant = read_jsonl(FIXTURES / "queries.jsonl"), "ci"
    else:
        setup("main")
        queries, variant = read_jsonl(EVAL / "datasets" / "retrieval_synth.jsonl"), "summary"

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
    write_result("retrieval", table, {"index": stats, **r}, variant)

    if ci:
        failed = [m for m, thr in CI_GATES.items() if r[m] < thr]
        for m, thr in CI_GATES.items():
            print(f"[gate] {m}={r[m]:.3f} >= {thr} ... {'FAIL' if m in failed else 'PASS'}")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
