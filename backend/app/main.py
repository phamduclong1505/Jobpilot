import io
import json
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from pypdf import PdfReader  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

import os  # noqa: E402

from . import ingest, llm, prompts  # noqa: E402
from . import match as matcher  # noqa: E402
from .agent import career, memory  # noqa: E402
from .agent.core import Budget  # noqa: E402
from .db import AgentRun, engine, get_session, init_db  # noqa: E402
from .rag.answer import ask  # noqa: E402
from .rag.retriever import RetrievalConfig, get_index  # noqa: E402

log = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app):
    init_db()
    import threading
    from .rag.retriever import get_index
    threading.Thread(target=get_index, daemon=True).start()  # dung index ngay luc khoi dong, khong doi request dau
    yield


app = FastAPI(title="JobPilot API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_origin_regex=os.getenv("CORS_ORIGIN_REGEX") or None,  # vd preview URL cua Vercel
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.get("/health")
def health():
    return {"ok": True}  # khong cham index: dung cho health check cua Render

MAX_CHARS = 12000


def guarded(fn, *args, **kw):
    try:
        with llm.track_usage() as u:
            out = fn(*args, **kw)
        return out, u.summary()
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))
    except llm.StructuredOutputError as e:
        raise HTTPException(502, f"Model returned invalid structured output: {e}")
    except Exception as e:  # loi mang, sai key...
        raise HTTPException(502, f"LLM/backend error: {type(e).__name__}: {e}")


@app.get("/api/health")
def health():
    return {"ok": True}


# ---------- Index / corpus ----------
@app.get("/api/index/stats")
def index_stats():
    return get_index().stats()


class IngestReq(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=10)
    sources: list[str] | None = None
    per_query: int = Field(30, ge=1, le=50)


@app.post("/api/index/ingest")
def index_ingest(req: IngestReq):
    out = ingest.crawl(req.queries, req.sources, req.per_query)
    return {**out, "index": get_index().stats()}


# ---------- CV ----------
@app.post("/api/cv/extract-text")
async def extract_text(file: UploadFile = File(...)):
    data = await file.read()
    if file.filename.lower().endswith(".pdf"):
        text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    else:
        text = data.decode("utf-8", errors="ignore")
    if not text.strip():
        raise HTTPException(400, "Could not read text from file")
    return {"text": text[:MAX_CHARS]}


class ParseReq(BaseModel):
    resume: str


@app.post("/api/cv/parse")
def parse_cv(req: ParseReq):
    model = llm.default_model("parse")
    (data, latency), usage = guarded(llm.chat_json, model, prompts.PARSE_SYSTEM, req.resume[:MAX_CHARS])
    return {"model": model, "latency": round(latency, 2), "result": data, "usage": usage}


# ---------- Search / Ask (RAG) ----------
class SearchReq(BaseModel):
    query: str = Field(min_length=2)
    config: dict = Field(default_factory=dict)


def _cfg(d: dict, **default) -> RetrievalConfig:
    try:
        return RetrievalConfig(**{**default, **d})
    except TypeError as e:
        raise HTTPException(400, f"bad config: {e}")


@app.post("/api/search")
def search(req: SearchReq):
    res, usage = guarded(get_index().search, req.query, _cfg(req.config))
    return {**res, "usage": usage}


@app.post("/api/ask")
def ask_api(req: SearchReq):
    res, usage = guarded(ask, req.query, _cfg(req.config, k=6))
    return {**res, "usage": usage}


# ---------- Match ----------
class MatchReq(BaseModel):
    resume: str
    jd: str = ""
    job_id: str | None = None


def _jd(req: MatchReq) -> str:
    if req.job_id:
        j = get_index().jobs.get(req.job_id)
        if not j:
            raise HTTPException(404, "job not found")
        return f"{j.title} @ {j.company}\n{j.description}"
    if not req.jd.strip():
        raise HTTPException(400, "jd or job_id required")
    return req.jd[:MAX_CHARS]


@app.post("/api/match")
def match_api(req: MatchReq):
    res, usage = guarded(matcher.match, req.resume[:MAX_CHARS], _jd(req))
    return {"result": res, "usage": usage}


# ---------- Agent ----------
class AgentReq(BaseModel):
    resume: str
    request: str = ""


@app.post("/api/agent/run")
def agent_run(req: AgentReq):
    model = llm.default_model("agent")
    budget = Budget(max_steps=6, max_cost_usd=0.05)  # search, get_job, match, shortlist, tra loi + 1 du phong
    out, _ = guarded(career.run, req.resume[:MAX_CHARS], req.request, model, budget)
    run_id = None
    try:
        with Session(engine) as s:
            run = AgentRun(request=req.request, final=out["final"], stopped=out["stopped"],
                           result=json.dumps({k: out[k] for k in ("shortlist", "matches")}, default=str),
                           trace=json.dumps(out["trace"], default=str), usage=json.dumps(out["usage"]))
            s.add(run)
            s.commit()
            run_id = run.id
    except SQLAlchemyError:  # luu lich su loi (vd. DB cu lech schema) khong duoc lam mat ket qua agent
        log.exception("could not save agent run")
    return {"run_id": run_id, "model": model, **out}


@app.get("/api/agent/tools")
def agent_tools():
    tools = career.build_tools("", {"seen": set(), "shortlist": [], "matches": {}})
    out = []
    for t in tools:
        params = t.schema["function"]["parameters"]
        req = set(params.get("required", []))
        args = [{"name": k, "type": v.get("type") or "/".join(x.get("type", "?") for x in v.get("anyOf", [])),
                 "required": k in req, "description": v.get("description", "")}
                for k, v in params.get("properties", {}).items()]
        out.append({"name": t.name, "description": t.description, "max_calls": t.max_calls, "args": args})
    return out


@app.get("/api/agent/runs")
def agent_runs(limit: int = 20, session: Session = Depends(get_session)):
    runs = session.exec(select(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit)).all()
    return [{"id": r.id, "mode": r.mode, "request": r.request, "stopped": r.stopped,
             "usage": json.loads(r.usage), "created_at": r.created_at} for r in runs]


@app.get("/api/agent/runs/{rid}")
def agent_run_get(rid: int, session: Session = Depends(get_session)):
    r = session.get(AgentRun, rid)
    if not r:
        raise HTTPException(404, "not found")
    return {**r.model_dump(exclude={"trace", "result", "usage"}), "trace": json.loads(r.trace),
            "result": json.loads(r.result), "usage": json.loads(r.usage)}


# ---------- Memory ----------
class MemoryIn(BaseModel):
    text: str = Field(min_length=3)
    kind: str = "preference"


@app.get("/api/memory")
def memory_list():
    return memory.all_items()


@app.post("/api/memory")
def memory_add(body: MemoryIn):
    return memory.add(body.text, body.kind)


@app.delete("/api/memory/{mid}")
def memory_delete(mid: int):
    memory.delete(mid)
    return {"ok": True}