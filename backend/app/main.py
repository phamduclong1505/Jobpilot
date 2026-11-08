import io
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from pypdf import PdfReader  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

from . import interview, llm, prompts, rag  # noqa: E402
from .db import (STATUSES, AgentRun, Application, InterviewSession, Memory,  # noqa: E402
                 Reminder, engine, get_session, init_db)
from .followup import run_followup  # noqa: E402
from .jobs_agent import run_job_search  # noqa: E402
from .memory import set_memory  # noqa: E402


def default_model(task: str) -> str:
    return os.getenv(f"{task.upper()}_MODEL", "groq-llama")


@asynccontextmanager
async def lifespan(_app):
    init_db()
    scheduler = None
    cron = os.getenv("FOLLOWUP_CRON", "").strip()
    if cron:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron import CronTrigger

        def job():
            try:
                run_followup(default_model("agent"), trigger="cron")
            except Exception as e:  # cron khong duoc lam sap server
                print("followup cron failed:", e)

        scheduler = BackgroundScheduler(timezone="UTC")
        scheduler.add_job(job, CronTrigger.from_crontab(cron, timezone="UTC"), id="followup")
        scheduler.start()
    yield
    if scheduler:
        scheduler.shutdown(wait=False)


app = FastAPI(title="JobPilot API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

MAX_CHARS = 12000  # gioi han do dai input de tiet kiem token


def run_llm(fn, *args):
    try:
        return fn(*args)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:  # loi mang, sai API key, model tra JSON hong...
        raise HTTPException(502, f"LLM error: {e}")


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/models")
def list_models():
    return {
        "models": list(llm.MODELS),
        "defaults": {t: default_model(t) for t in ["parse", "match", "write", "agent", "interview"]},
    }


@app.post("/api/cv/extract-text")
async def extract_text(file: UploadFile = File(...)):
    data = await file.read()
    if file.filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        text = data.decode("utf-8", errors="ignore")
    if not text.strip():
        raise HTTPException(400, "Could not read text from file")
    return {"text": text[:MAX_CHARS]}


class ParseReq(BaseModel):
    resume: str
    model: str | None = None


@app.post("/api/cv/parse")
def parse_cv(req: ParseReq):
    model = req.model or default_model("parse")
    data, latency = run_llm(llm.chat_json, model, prompts.PARSE_SYSTEM, req.resume[:MAX_CHARS])
    return {"model": model, "latency": round(latency, 2), "result": data}


class MatchReq(BaseModel):
    resume: str
    jd: str
    model: str | None = None
    rag: bool = True


@app.post("/api/match")
def match(req: MatchReq):
    model = req.model or default_model("match")
    resume, jd = req.resume[:MAX_CHARS], req.jd[:MAX_CHARS]
    if not req.rag:
        data, latency = run_llm(llm.chat_json, model, prompts.MATCH_SYSTEM, prompts.match_user(resume, jd))
        return {"model": model, "latency": round(latency, 2), "result": data}

    # RAG: embedding + truy hoi bang chung -> LLM cham -> tron voi diem ngu nghia
    sem = rag.semantic_match(resume, jd)
    user = prompts.match_user(resume, jd) + "\n\n" + rag.evidence_prompt(sem)
    data, latency = run_llm(llm.chat_json, model, prompts.MATCH_RAG_SYSTEM, user)
    llm_score = int(data.get("score") or 0)
    data["llm_score"] = llm_score
    data["semantic_score"] = sem["semantic_score"]
    data["score"] = round(0.7 * llm_score + 0.3 * sem["semantic_score"])
    return {"model": model, "latency": round(latency, 2), "result": data, "semantic": sem}


@app.post("/api/cover-letter")
def cover_letter(req: MatchReq):
    model = req.model or default_model("write")
    user = prompts.match_user(req.resume[:MAX_CHARS], req.jd[:MAX_CHARS])
    text, latency = run_llm(llm.chat, model, prompts.COVER_SYSTEM, user, 0.7)
    return {"model": model, "latency": round(latency, 2), "result": text}




# ---------- Applications (Kanban CRUD) ----------
class AppIn(BaseModel):
    company: str
    role: str
    url: str = ""
    score: int | None = None
    status: str = "saved"
    notes: str = ""
    jd: str = ""
    contact: str = ""
    source: str = ""
    next_follow_up: datetime | None = None


class AppPatch(BaseModel):
    company: str | None = None
    role: str | None = None
    url: str | None = None
    score: int | None = None
    status: str | None = None
    notes: str | None = None
    jd: str | None = None
    contact: str | None = None
    next_follow_up: datetime | None = None


def _get_app(session: Session, app_id: int) -> Application:
    item = session.get(Application, app_id)
    if not item:
        raise HTTPException(404, "Not found")
    return item


@app.get("/api/applications")
def list_apps(session: Session = Depends(get_session)):
    return session.exec(select(Application).order_by(Application.created_at.desc())).all()


@app.get("/api/applications/{app_id}")
def get_app(app_id: int, session: Session = Depends(get_session)):
    return _get_app(session, app_id)


@app.post("/api/applications")
def create_app(body: AppIn, session: Session = Depends(get_session)):
    if body.status not in STATUSES:
        raise HTTPException(400, f"status must be one of {STATUSES}")
    item = Application(**body.model_dump())
    if item.status != "saved":
        item.applied_at = datetime.utcnow()
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


@app.patch("/api/applications/{app_id}")
def update_app(app_id: int, body: AppPatch, session: Session = Depends(get_session)):
    item = _get_app(session, app_id)
    changes = body.model_dump(exclude_unset=True)
    if "status" in changes:
        if changes["status"] not in STATUSES:
            raise HTTPException(400, f"status must be one of {STATUSES}")
        if changes["status"] != item.status:
            if changes["status"] == "applied" and not item.applied_at:
                item.applied_at = datetime.utcnow()
            # doi trang thai -> cac nhac nho cu khong con dung
            for r in session.exec(select(Reminder).where(Reminder.app_id == app_id, Reminder.done == False)):  # noqa: E712
                r.done = True
                session.add(r)
    for k, v in changes.items():
        setattr(item, k, v)
    item.last_activity_at = datetime.utcnow()
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


@app.delete("/api/applications/{app_id}")
def delete_app(app_id: int, session: Session = Depends(get_session)):
    session.delete(_get_app(session, app_id))
    for r in session.exec(select(Reminder).where(Reminder.app_id == app_id)):
        session.delete(r)
    session.commit()
    return {"ok": True}


# ---------- Reminders + follow-up agent ----------
@app.get("/api/reminders")
def list_reminders(include_done: bool = False, session: Session = Depends(get_session)):
    q = select(Reminder).order_by(Reminder.due_at)
    if not include_done:
        q = q.where(Reminder.done == False)  # noqa: E712
    return session.exec(q).all()


class ReminderPatch(BaseModel):
    done: bool | None = None
    message: str | None = None
    email_draft: str | None = None


@app.patch("/api/reminders/{rid}")
def update_reminder(rid: int, body: ReminderPatch, session: Session = Depends(get_session)):
    r = session.get(Reminder, rid)
    if not r:
        raise HTTPException(404, "Not found")
    for k, v in body.model_dump(exclude_unset=True).items():
        setattr(r, k, v)
    session.add(r)
    session.commit()
    session.refresh(r)
    return r


@app.delete("/api/reminders/{rid}")
def delete_reminder(rid: int, session: Session = Depends(get_session)):
    r = session.get(Reminder, rid)
    if r:
        session.delete(r)
        session.commit()
    return {"ok": True}


class AgentReq(BaseModel):
    model: str | None = None


@app.post("/api/agent/followup")
def followup_now(req: AgentReq):
    model = req.model or default_model("agent")
    return {"model": model, **run_llm(run_followup, model)}


@app.get("/api/agent/runs")
def agent_runs(limit: int = 10, session: Session = Depends(get_session)):
    runs = session.exec(select(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit)).all()
    return [{**r.model_dump(exclude={"trace"}), "trace": json.loads(r.trace)} for r in runs]


@app.get("/api/agent/schedule")
def agent_schedule():
    return {"followup_cron": os.getenv("FOLLOWUP_CRON", "").strip() or None, "timezone": "UTC"}


# ---------- Job search agent ----------
class JobSearchReq(BaseModel):
    resume: str
    request: str = ""
    max_results: int = 8
    model: str | None = None


@app.post("/api/agent/jobs")
def job_search(req: JobSearchReq):
    model = req.model or default_model("agent")
    out = run_llm(run_job_search, model, req.resume[:MAX_CHARS], req.request, min(req.max_results, 20))
    with Session(engine) as s:
        s.add(AgentRun(kind="job_search", summary=out["final"], trace=json.dumps(out["trace"])))
        s.commit()
    return {"model": model, **out}


# ---------- Memory CRUD ----------
class MemoryIn(BaseModel):
    key: str
    value: str


@app.get("/api/memory")
def list_memory(session: Session = Depends(get_session)):
    return session.exec(select(Memory).order_by(Memory.key)).all()


@app.put("/api/memory")
def put_memory(body: MemoryIn):
    if not body.key.strip():
        raise HTTPException(400, "key required")
    return set_memory(body.key.strip(), body.value)


@app.delete("/api/memory/{mid}")
def delete_memory(mid: int, session: Session = Depends(get_session)):
    m = session.get(Memory, mid)
    if m:
        session.delete(m)
        session.commit()
    return {"ok": True}


# ---------- Mock interview (multi-turn) ----------
class InterviewStart(BaseModel):
    jd: str
    resume: str = ""
    role: str = ""
    num_questions: int = 5
    language: str = "Vietnamese"
    model: str | None = None


class InterviewAnswer(BaseModel):
    answer: str


def _iv_view(iv: InterviewSession) -> dict:
    turns = json.loads(iv.turns)
    return {"id": iv.id, "role": iv.role, "status": iv.status, "model": iv.model,
            "total_planned": len(json.loads(iv.plan)), "turns": turns,
            "current_question": turns[-1]["question"] if iv.status == "active" and turns else None,
            "summary": json.loads(iv.summary) if iv.summary else None, "created_at": iv.created_at}


def _iv_lang(iv: InterviewSession) -> str:
    plan = json.loads(iv.plan)
    return plan[0].get("_lang", "Vietnamese") if plan else "Vietnamese"


@app.post("/api/interview/start")
def interview_start(req: InterviewStart, session: Session = Depends(get_session)):
    model = req.model or default_model("interview")
    n = max(1, min(req.num_questions, 10))
    qs = run_llm(interview.plan, model, req.jd[:MAX_CHARS], req.resume[:MAX_CHARS], n, req.language)
    if not qs:
        raise HTTPException(502, "LLM returned no questions")
    qs[0]["_lang"] = req.language
    first = {"question": qs[0]["question"], "type": qs[0].get("type"), "focus": qs[0].get("focus"),
             "kind": "main", "plan_index": 0}
    iv = InterviewSession(role=req.role, jd=req.jd[:MAX_CHARS], resume=req.resume[:MAX_CHARS], model=model,
                          plan=interview.dumps(qs), turns=interview.dumps([first]))
    session.add(iv)
    session.commit()
    session.refresh(iv)
    return _iv_view(iv)


def _finish(iv: InterviewSession, turns: list[dict]):
    answered = [t for t in turns if t.get("answer") is not None]
    iv.status = "done"
    iv.turns = interview.dumps(answered)
    if answered:
        iv.summary = interview.dumps(run_llm(interview.summarize, iv.model, iv.jd, answered, _iv_lang(iv)))


@app.post("/api/interview/{iid}/answer")
def interview_answer(iid: int, body: InterviewAnswer, session: Session = Depends(get_session)):
    iv = session.get(InterviewSession, iid)
    if not iv:
        raise HTTPException(404, "Not found")
    if iv.status != "active":
        raise HTTPException(400, "Interview already finished")
    plan, turns = json.loads(iv.plan), json.loads(iv.turns)
    cur = turns[-1]
    cur["answer"] = body.answer
    cur.update(run_llm(interview.grade, iv.model, iv.jd, iv.resume, turns, _iv_lang(iv)))

    follow, nxt = cur.get("follow_up"), cur["plan_index"] + 1
    if follow and cur["kind"] == "main":  # toi da 1 cau hoi van cho moi cau chinh
        turns.append({"question": follow, "kind": "follow_up", "plan_index": cur["plan_index"],
                      "type": cur.get("type"), "focus": cur.get("focus")})
        iv.turns = interview.dumps(turns)
    elif nxt < len(plan):
        q = plan[nxt]
        turns.append({"question": q["question"], "type": q.get("type"), "focus": q.get("focus"),
                      "kind": "main", "plan_index": nxt})
        iv.turns = interview.dumps(turns)
    else:
        _finish(iv, turns)
    session.add(iv)
    session.commit()
    session.refresh(iv)
    return _iv_view(iv)


@app.post("/api/interview/{iid}/finish")
def interview_finish(iid: int, session: Session = Depends(get_session)):
    iv = session.get(InterviewSession, iid)
    if not iv:
        raise HTTPException(404, "Not found")
    if iv.status == "active":
        _finish(iv, json.loads(iv.turns))
        session.add(iv)
        session.commit()
        session.refresh(iv)
    return _iv_view(iv)


@app.get("/api/interview")
def interview_list(session: Session = Depends(get_session)):
    rows = session.exec(select(InterviewSession).order_by(InterviewSession.created_at.desc()).limit(20)).all()
    return [{"id": r.id, "role": r.role, "status": r.status, "created_at": r.created_at,
             "overall_score": json.loads(r.summary).get("overall_score") if r.summary else None} for r in rows]


@app.get("/api/interview/{iid}")
def interview_get(iid: int, session: Session = Depends(get_session)):
    iv = session.get(InterviewSession, iid)
    if not iv:
        raise HTTPException(404, "Not found")
    return _iv_view(iv)
