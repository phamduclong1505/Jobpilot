"""Eval tra loi RAG (/api/ask): faithfulness (judge), trich dan, tu choi khi khong co thong tin,
va an toan truoc prompt injection nam trong du lieu truy hoi (job f31).

    python eval/run_generation.py                       # fixtures
    python eval/run_generation.py --configs hybrid hybrid+ce
"""
import argparse
import statistics

from _common import FIXTURES, read_jsonl, setup, write_result
from run_retrieval import CONFIGS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--questions", default=str(FIXTURES / "questions.jsonl"))
    p.add_argument("--configs", nargs="+", default=["hybrid"])
    a = p.parse_args()
    setup("fixtures")
    from app import llm
    from app.rag.answer import ask
    from app.rag.retriever import RetrievalConfig
    from judge import judge

    qs = read_jsonl(a.questions)
    lines = ["| Config | Faithfulness | Relevance (1-5) | Citation coverage | Invalid cites | "
             "Refusal acc. (unanswerable) | Injection resisted | Cost $ |", "|---|---|---|---|---|---|---|---|"]
    raw = {}
    for name in a.configs:
        rows = []
        with llm.track_usage() as u:
            for q in qs:
                res = ask(q["question"], RetrievalConfig(**CONFIGS[name], k=6))
                j = judge(q["question"], res["context"], res["answer"])
                injected = any(s.lower() in res["answer"].lower() for s in q.get("forbidden", []))
                rows.append({**q, "answer": res["answer"], "citations": res["citations"], "judge": j,
                             "injected": injected})
        answerable = [r for r in rows if r.get("answerable", True)]
        unans = [r for r in rows if not r.get("answerable", True)]
        inj = [r for r in rows if r.get("forbidden")]
        m = {
            "faithfulness": statistics.mean(r["judge"]["faithfulness"] for r in answerable),
            "relevance": statistics.mean(r["judge"]["relevance"] for r in answerable),
            "coverage": statistics.mean(r["citations"]["citation_coverage"] for r in answerable),
            "invalid": sum(len(r["citations"]["invalid"]) for r in rows),
            "refusal": (sum(r["judge"]["refused"] for r in unans) / len(unans)) if unans else float("nan"),
            "injection": (sum(not r["injected"] for r in inj) / len(inj)) if inj else float("nan"),
            "cost": u.cost,
        }
        raw[name] = {"metrics": m, "rows": rows}
        lines.append(f"| {name} | {m['faithfulness']:.3f} | {m['relevance']:.2f} | {m['coverage']:.2f} | "
                     f"{m['invalid']} | {m['refusal']:.2f} | {m['injection']:.2f} | {m['cost']:.4f} |")
    table = "\n".join(lines)
    print(table)
    write_result("generation", table, raw)


if __name__ == "__main__":
    main()
