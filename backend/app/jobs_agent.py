"""Agent tim viec: tu quyet dinh tim o nguon nao, voi tu khoa gi, cham do phu hop
(embedding) roi chon shortlist. Tin day du giu o server, LLM chi thay ban rut gon."""

from . import job_sources, rag
from .agent import Tool, run_agent
from .memory import REMEMBER_TOOL, memory_block

SYSTEM = """You are a job-search agent. Goal: find open positions that fit the candidate.
Process:
1. Read the candidate resume and long-term memory (preferences). Decide 2-4 good search queries
   (job titles / core skills, short, in English).
2. Call search_jobs (try several sources/queries) and optionally fetch_rss.
3. Call rank_jobs on the promising job ids to get semantic fit scores vs the resume.
4. Call shortlist with the best jobs (max {max_results}), each with a one-sentence reason.
   Respect preferences in memory and in the user request (location, seniority, stack).
5. If the user states a new durable preference, call remember.
Then reply with a short summary in Vietnamese. Never invent jobs or ids."""


def run_job_search(model: str, resume: str, request: str, max_results: int = 8) -> dict:
    found: dict[str, dict] = {}
    scores: dict[str, int] = {}
    picked: list[dict] = []

    def _brief(jobs):
        for j in jobs:
            found[j["id"]] = j
        return [{k: j[k] for k in ("id", "title", "company", "location", "tags", "posted_at")} for j in jobs]

    def search_jobs(query: str, source: str = "remotive", limit: int = 15):
        srcs = list(job_sources.SOURCES) if source == "all" else [source]
        out, errors = [], {}
        for s in srcs:
            try:
                out += job_sources.SOURCES[s](query, min(int(limit), 30))
            except Exception as e:
                errors[s] = str(e)[:120]
        return {"count": len(out), "jobs": _brief(out), **({"errors": errors} if errors else {})}

    def fetch_rss(query: str = "", url: str = job_sources.DEFAULT_RSS, limit: int = 15):
        jobs = job_sources.rss(url, query, min(int(limit), 30))
        return {"count": len(jobs), "jobs": _brief(jobs)}

    def rank_jobs(job_ids: list[str]):
        ids = [i for i in job_ids if i in found][:40]
        if not ids:
            return {"error": "no known job ids; call search_jobs first"}
        texts = [f"{found[i]['title']}. {' '.join(found[i]['tags'])}. {found[i]['description']}" for i in ids]
        for i, sc in zip(ids, rag.score_texts(resume, texts)):
            scores[i] = sc
        return {"scores": sorted(({"id": i, "title": found[i]["title"], "fit": scores[i]} for i in ids),
                                 key=lambda x: -x["fit"])}

    def shortlist(items: list[dict]):
        for it in items[:max_results]:
            j = found.get(it.get("id"))
            if j and all(p["id"] != j["id"] for p in picked):
                picked.append({**j, "fit": scores.get(j["id"]), "reason": it.get("reason", "")})
        return {"shortlisted": len(picked)}

    str_ = {"type": "string"}
    tools = [
        Tool(search_jobs, "Search job boards via public APIs.", {
            "type": "object", "properties": {
                "query": {**str_, "description": "keywords, e.g. 'python backend'"},
                "source": {"type": "string", "enum": [*job_sources.SOURCES, "all"]},
                "limit": {"type": "integer"}}, "required": ["query"]}),
        Tool(fetch_rss, "Read a job RSS feed (default: We Work Remotely programming) filtered by keywords.", {
            "type": "object", "properties": {"query": str_, "url": str_, "limit": {"type": "integer"}}}),
        Tool(rank_jobs, "Semantic fit score 0-100 between resume and jobs (embedding similarity).", {
            "type": "object", "properties": {"job_ids": {"type": "array", "items": str_}},
            "required": ["job_ids"]}),
        Tool(shortlist, "Submit the final selected jobs.", {
            "type": "object", "properties": {"items": {"type": "array", "items": {
                "type": "object", "properties": {"id": str_, "reason": str_}, "required": ["id"]}}},
            "required": ["items"]}),
        REMEMBER_TOOL,
    ]
    user = f"{memory_block()}\n\nUSER REQUEST: {request or '(none)'}\n\nRESUME:\n{resume[:4000]}"
    out = run_agent(model, SYSTEM.format(max_results=max_results), user, tools, max_steps=10)
    if not picked and scores:  # LLM quen goi shortlist -> lay top theo diem
        for i in sorted(scores, key=lambda i: -scores[i])[:max_results]:
            picked.append({**found[i], "fit": scores[i], "reason": "Top semantic fit"})
    picked.sort(key=lambda j: -(j["fit"] or 0))
    return {**out, "jobs": picked, "searched": len(found)}
