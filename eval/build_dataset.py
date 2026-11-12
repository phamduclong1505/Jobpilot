"""Sinh bo query eval ban tu dong tren corpus that (sau khi crawl).

1. Lay mau N job; LLM sinh 3 query theo 3 kieu: keyword / cau tu nhien / dien dat lai KHONG dung
   tu trong tieu de (de kiem tra truy hoi ngu nghia). Job goc = relevance 2.
2. Pooling: chay hybrid lay top-8 cho moi query, LLM cham cac ung vien khac 0/1/2
   -> nhan da muc, giam loi "chi 1 dap an dung".
3. Ghi ra eval/data/retrieval_synth.jsonl voi verified=false -> nen duyet tay mot phan
   (sua/xoa dong sai, dat verified=true) truoc khi bao cao so lieu.

    python eval/build_dataset.py --n 60
"""
import argparse
import json
import random
from typing import Literal

from pydantic import BaseModel, Field

from _common import EVAL, setup


class Queries(BaseModel):
    keyword: str = Field(description="3-6 keywords a job seeker would type")
    natural: str = Field(description="a natural-language request, one sentence")
    paraphrase: str = Field(description="describe the job WITHOUT using any word from its title")


class Grade(BaseModel):
    id: int
    grade: Literal[0, 1, 2] = Field(description="2=highly relevant, 1=partially, 0=not relevant")


class Grades(BaseModel):
    grades: list[Grade]


GEN_SYSTEM = "You write realistic job-search queries for which the given job posting is a top answer."
GRADE_SYSTEM = """Grade how relevant each job posting is for the search query (2 high, 1 partial, 0 no).
Grade every candidate number."""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(EVAL / "data" / "retrieval_synth.jsonl"))
    a = p.parse_args()
    setup("main")
    from app import llm
    from app.rag.retriever import RetrievalConfig, get_index

    index = get_index()
    jobs = list(index.jobs.values())
    random.Random(a.seed).shuffle(jobs)
    model = llm.default_model("judge")
    out = []
    for j in jobs[: a.n]:
        qs = llm.structured(model, GEN_SYSTEM, f"{j.title} @ {j.company}\n{j.description[:2500]}", Queries)
        for style, q in qs.model_dump().items():
            rel = {j.id: 2}
            hits = [h for h in index.search(q, RetrievalConfig(k=8))["hits"] if h["job_id"] != j.id]
            if hits:
                listing = "\n".join(f"[{i}] {h['title']} @ {h['company']}: "
                                    + " ".join(c["text"] for c in h["chunks"])[:500] for i, h in enumerate(hits))
                g = llm.structured(model, GRADE_SYSTEM, f"QUERY: {q}\n\nCANDIDATES:\n{listing}", Grades)
                for item in g.grades:
                    if 0 <= item.id < len(hits) and item.grade > 0:
                        rel[hits[item.id]["job_id"]] = item.grade
            out.append({"id": f"{j.id}-{style}", "query": q, "style": style, "relevant": rel, "verified": False})
        print(f"{len(out)} queries", end="\r")
    with open(a.out, "w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nwrote {len(out)} queries -> {a.out}")


if __name__ == "__main__":
    main()
