"""Nap tin tuyen dung vao corpus: crawl tu API cong khai hoac doc file JSONL -> chuan hoa -> chunk.

    python -m app.ingest --queries python backend "machine learning" data --per-query 30
    python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl
"""
import argparse
import json
import re
from pathlib import Path

from sqlmodel import Session, delete, select

from . import job_sources
from .db import Chunk, Job, engine, init_db
from .rag.chunking import chunk_job
from .rag.retriever import invalidate

_SENIORITY = [("intern", r"\bintern(ship)?\b"), ("lead", r"\b(lead|principal|staff|head of|architect)\b"),
              ("senior", r"\b(senior|sr\.?)\b"), ("junior", r"\b(junior|jr\.?|entry[- ]level|graduate)\b"),
              ("mid", r"\b(mid[- ]?level|intermediate)\b")]
_REMOTE = re.compile(r"\b(remote|anywhere|worldwide|work from home|distributed)\b", re.I)


def infer_seniority(title: str) -> str:
    for name, rx in _SENIORITY:
        if re.search(rx, title, re.I):
            return name
    return ""


def normalize(raw: dict) -> dict:
    title = re.sub(r"\s+", " ", raw.get("title", "")).strip()
    loc = re.sub(r"\s+", " ", raw.get("location") or "").strip()
    remote = raw.get("remote")
    if remote is None:
        remote = bool(_REMOTE.search(loc)) or raw.get("source") in ("remotive", "remoteok", "rss")
    return {
        "id": str(raw["id"]), "source": raw.get("source", "file"), "title": title,
        "company": re.sub(r"\s+", " ", raw.get("company", "")).strip(), "location": loc or "Remote",
        "remote": bool(remote), "seniority": raw.get("seniority") or infer_seniority(title),
        "tags": json.dumps(raw.get("tags") or []), "url": raw.get("url", ""),
        "description": raw.get("description", ""), "posted_at": str(raw.get("posted_at", ""))[:10],
    }


def upsert(jobs: list[dict]) -> dict:
    init_db()
    added = updated = 0
    with Session(engine) as s:
        for raw in jobs:
            data = normalize(raw)
            if not data["title"] or len(data["description"]) < 50:
                continue
            old = s.get(Job, data["id"])
            if old and old.description == data["description"]:
                continue
            if old:
                for k, v in data.items():
                    setattr(old, k, v)
                s.exec(delete(Chunk).where(Chunk.job_id == data["id"]))
                updated += 1
            else:
                s.add(Job(**data))
                added += 1
            for c in chunk_job(data["title"], data["company"], data["description"]):
                s.add(Chunk(job_id=data["id"], ord=c.ord, section=c.section, text=c.text, ctx=c.ctx))
        s.commit()
        total = len(s.exec(select(Job.id)).all())
    invalidate()
    return {"added": added, "updated": updated, "total_jobs": total}


def crawl(queries: list[str], sources: list[str] | None = None, per_query: int = 30) -> dict:
    found, errors = {}, {}
    for q in queries:
        for name in sources or list(job_sources.SOURCES):
            try:
                for j in job_sources.SOURCES[name](q, per_query):
                    found[j["id"]] = j
            except Exception as e:
                errors[f"{name}:{q}"] = str(e)[:150]
    return {**upsert(list(found.values())), "fetched": len(found), "errors": errors}


def load_jsonl(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return upsert([json.loads(line) for line in f if line.strip()])


def main():
    from dotenv import load_dotenv
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--queries", nargs="*", default=[])
    p.add_argument("--sources", nargs="*", default=None)
    p.add_argument("--per-query", type=int, default=30)
    p.add_argument("--jsonl")
    a = p.parse_args()
    if a.jsonl:
        print(load_jsonl(a.jsonl))
    if a.queries:
        print(crawl(a.queries, a.sources, a.per_query))


if __name__ == "__main__":
    main()
