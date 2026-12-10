"""Sinh bo query co nhan cho eval retrieval tren corpus that (khong phai script do, khong ghi ket qua).

    python eval/datasets/make_retrieval_queries.py   ->  eval/datasets/retrieval_synth.jsonl (doc boi run_retrieval.py)
"""
import argparse
import json
import os
import random
import time
from typing import Literal
from pydantic import BaseModel, Field
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # de import eval/lib khi chay tu thu muc con
from lib.common import EVAL, setup  # noqa: E402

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
GRADE_SYSTEM = """Grade how relevant each job posting is for the search query (2 high, 1 partial, 0 no). Grade every candidate number."""

def call_with_retry(fn, *args, max_retries=6, base_delay=4.0, **kwargs):
    """Tự động đợi và thử lại nếu dính lỗi Rate Limit (429)."""
    for attempt in range(max_retries):
        try:
            res = fn(*args, **kwargs)
            time.sleep(1.5)  # Nghỉ nhẹ giữa các request để tránh chạm ngưỡng RPM
            return res
        except Exception as e:
            err_msg = str(e).lower()
            if "429" in err_msg or "rate" in err_msg or "quota" in err_msg or "limit" in err_msg:
                wait = base_delay * (2 ** attempt) + random.uniform(0.5, 2.0)
                print(f"\n[Rate limit] Đang đợi {wait:.1f}s trước khi thử lại (lần {attempt + 1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Vượt quá số lần thử lại do Rate Limit.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=60)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(EVAL / "datasets" / "retrieval_synth.jsonl"))
    a = p.parse_args()
    
    setup("main")
    from app import llm
    from app.rag.retriever import RetrievalConfig, get_index

    index = get_index()
    jobs = list(index.jobs.values())
    random.Random(a.seed).shuffle(jobs)
    model = llm.default_model("judge")

    # 1. Đọc các dòng đã chạy trước đó để Resume nếu bị ngắt
    done_ids = set()
    if os.path.exists(a.out):
        with open(a.out, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["id"])
        print(f"Tìm thấy {len(done_ids)} queries đã tạo trước đó, sẽ bỏ qua.")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    written = len(done_ids)

    # 2. Mở file ở chế độ append ('a') để lưu ngay từng dòng
    with open(a.out, "a", encoding="utf-8") as f:
        for j in jobs[: a.n]:
            # Bỏ qua job này nếu đã có đủ 3 style
            if all(f"{j.id}-{s}" in done_ids for s in ("keyword", "natural", "paraphrase")):
                continue

            qs = call_with_retry(
                llm.structured,
                model,
                GEN_SYSTEM,
                f"{j.title} @ {j.company}\n{j.description[:2500]}",
                Queries,
            )

            for style, q in qs.model_dump().items():
                row_id = f"{j.id}-{style}"
                if row_id in done_ids:
                    continue

                rel = {j.id: 2}
                hits = [h for h in index.search(q, RetrievalConfig(k=8))["hits"] if h["job_id"] != j.id]
                
                if hits:
                    listing = "\n".join(
                        f"[{i}] {h['title']} @ {h['company']}: " + " ".join(c["text"] for c in h["chunks"])[:500]
                        for i, h in enumerate(hits)
                    )
                    g = call_with_retry(
                        llm.structured,
                        model,
                        GRADE_SYSTEM,
                        f"QUERY: {q}\n\nCANDIDATES:\n{listing}",
                        Grades,
                    )
                    for item in g.grades:
                        if 0 <= item.id < len(hits) and item.grade > 0:
                            rel[hits[item.id]["job_id"]] = item.grade

                row = {"id": row_id, "query": q, "style": style, "relevant": rel, "verified": False}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()  # Đẩy dữ liệu xuống ổ cứng ngay lập tức
                written += 1
                print(f"{written} queries", end="\r")

    print(f"\nHoàn tất! Tổng cộng {written} queries -> {a.out}")

if __name__ == "__main__":
    main()
