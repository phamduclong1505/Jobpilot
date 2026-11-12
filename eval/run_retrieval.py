"""Ablation truy hoi: cung bo query, doi tung thanh phan cua pipeline.

    python eval/run_retrieval.py --offline                       # CI: fixtures, khong can API key
    python eval/run_retrieval.py --configs all                   # fixtures + embedding that + LLM
    python eval/run_retrieval.py --corpus main --queries eval/data/retrieval_synth.jsonl
    python eval/run_retrieval.py --offline --gate "hybrid:ndcg@10>=0.75" "bm25:recall@10>=0.8"
"""
import argparse
import re
import statistics
import sys
import time

from _common import FIXTURES, read_jsonl, setup, write_result

CONFIGS = {
    "bm25": dict(mode="bm25"),
    "vector": dict(mode="vector"),
    "hybrid": dict(mode="hybrid"),
    "hybrid+ce": dict(mode="hybrid", rerank="cross-encoder"),
    "hybrid+llm-rerank": dict(mode="hybrid", rerank="llm"),
    "hybrid+hyde": dict(mode="hybrid", hyde=True),
    "hybrid+rewrite": dict(mode="hybrid", rewrite=True),
    "hybrid+multi_query": dict(mode="hybrid", multi_query=True),
}
OFFLINE = ["bm25", "vector", "hybrid"]
METRICS = ["recall@5", "recall@10", "mrr", "ndcg@10", "hit@1"]


def evaluate(name: str, queries: list[dict], k: int) -> dict:
    from app import llm
    from app.rag.retriever import RetrievalConfig, get_index
    import metrics as M

    index = get_index()
    cfg = RetrievalConfig(**CONFIGS[name], k=k, candidates=max(k, 20))
    rows, lat = [], []
    with llm.track_usage() as usage:
        for q in queries:
            t = time.time()
            ranked = [h["job_id"] for h in index.search(q["query"], cfg)["hits"]]
            lat.append((time.time() - t) * 1000)
            rel = q["relevant"]
            rows.append({"id": q["id"], "query": q["query"], "ranked": ranked[:k],
                         "recall@5": M.recall_at_k(ranked, rel, 5), "recall@10": M.recall_at_k(ranked, rel, 10),
                         "mrr": M.mrr(ranked, rel), "ndcg@10": M.ndcg_at_k(ranked, rel, 10),
                         "hit@1": M.hit_at_k(ranked, rel, 1)})
    agg = {m: statistics.mean(r[m] for r in rows) for m in METRICS}
    return {"config": name, **agg, "p50_ms": M.percentile(lat, 0.5), "p95_ms": M.percentile(lat, 0.95),
            "cost_usd": usage.cost, "n": len(rows), "per_query": rows}


def check_gates(results: dict, gates: list[str]) -> list[str]:
    failures = []
    for g in gates:
        m = re.fullmatch(r"([\w+:-]+):([\w@]+)>=([\d.]+)", g.strip())
        if not m:
            raise SystemExit(f"bad gate '{g}' (expected config:metric>=value)")
        cfg, metric, thr = m.group(1), m.group(2), float(m.group(3))
        val = results[cfg][metric]
        status = "PASS" if val >= thr else "FAIL"
        print(f"[gate] {cfg} {metric}={val:.3f} >= {thr} ... {status}")
        if val < thr:
            failures.append(g)
    return failures


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="fixtures", choices=["fixtures", "main"])
    p.add_argument("--queries", default=str(FIXTURES / "queries.jsonl"))
    p.add_argument("--configs", nargs="+", default=None, help="ten config hoac 'all'")
    p.add_argument("--offline", action="store_true", help="hashing embedding, khong LLM (CI)")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--gate", nargs="*", default=[])
    p.add_argument("--out", default="retrieval")
    a = p.parse_args()

    setup(a.corpus, a.offline)
    from app.rag.retriever import get_index
    stats = get_index().stats()
    print(f"index: {stats}")

    names = a.configs or OFFLINE
    if names == ["all"]:
        names = list(CONFIGS)
    if a.offline:
        names = [n for n in names if n in OFFLINE]
    queries = read_jsonl(a.queries)

    results = {}
    for n in names:
        print(f"running {n} on {len(queries)} queries...")
        try:
            results[n] = evaluate(n, queries, a.k)
        except Exception as e:  # vd. thieu sentence-transformers / API key
            print(f"  skipped {n}: {type(e).__name__}: {e}")

    head = "| Config | " + " | ".join(METRICS) + " | p50 ms | p95 ms | Cost $ |"
    lines = [f"Corpus: {stats['jobs']} jobs / {stats['chunks']} chunks · embedding `{stats['embedding_backend']}`"
             f" · {len(queries)} queries", "", head, "|" + "---|" * (len(METRICS) + 4)]
    for r in results.values():
        lines.append(f"| {r['config']} | " + " | ".join(f"{r[m]:.3f}" for m in METRICS)
                     + f" | {r['p50_ms']:.0f} | {r['p95_ms']:.0f} | {r['cost_usd']:.4f} |")
    table = "\n".join(lines)
    print("\n" + table)
    write_result(a.out, table, {"index": stats, "results": results})

    failures = check_gates(results, a.gate)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
