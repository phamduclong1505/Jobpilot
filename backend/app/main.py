import io
import os

from dotenv import load_dotenv

load_dotenv()

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel  # noqa: E402
from pypdf import PdfReader  # noqa: E402
from sqlmodel import Session, select  # noqa: E402

from . import llm, prompts  # noqa: E402
from .db import STATUSES, Application, get_session, init_db  # noqa: E402

app = FastAPI(title="JobPilot API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:5173").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)
init_db()

MAX_CHARS = 12000  # gioi han do dai input de tiet kiem token


def default_model(task: str) -> str:
    return os.getenv(f"{task.upper()}_MODEL", "groq-llama")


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
        "defaults": {t: default_model(t) for t in ["parse", "match", "write"]},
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


@app.post("/api/match")
def match(req: MatchReq):
    model = req.model or default_model("match")
    user = prompts.match_user(req.resume[:MAX_CHARS], req.jd[:MAX_CHARS])
    data, latency = run_llm(llm.chat_json, model, prompts.MATCH_SYSTEM, user)
    return {"model": model, "latency": round(latency, 2), "result": data}


@app.post("/api/cover-letter")
def cover_letter(req: MatchReq):
    model = req.model or default_model("write")
    user = prompts.match_user(req.resume[:MAX_CHARS], req.jd[:MAX_CHARS])
    text, latency = run_llm(llm.chat, model, prompts.COVER_SYSTEM, user, 0.7)
    return {"model": model, "latency": round(latency, 2), "result": text}


# ---------- Applications (Kanban) ----------
class AppIn(BaseModel):
    company: str
    role: str
    url: str = ""
    score: int | None = None


class StatusIn(BaseModel):
    status: str


@app.get("/api/applications")
def list_apps(session: Session = Depends(get_session)):
    return session.exec(select(Application).order_by(Application.created_at.desc())).all()


@app.post("/api/applications")
def create_app(body: AppIn, session: Session = Depends(get_session)):
    item = Application(**body.model_dump())
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


@app.patch("/api/applications/{app_id}")
def update_status(app_id: int, body: StatusIn, session: Session = Depends(get_session)):
    if body.status not in STATUSES:
        raise HTTPException(400, f"status must be one of {STATUSES}")
    item = session.get(Application, app_id)
    if not item:
        raise HTTPException(404, "Not found")
    item.status = body.status
    session.add(item)
    session.commit()
    session.refresh(item)
    return item


@app.delete("/api/applications/{app_id}")
def delete_app(app_id: int, session: Session = Depends(get_session)):
    item = session.get(Application, app_id)
    if not item:
        raise HTTPException(404, "Not found")
    session.delete(item)
    session.commit()
    return {"ok": True}
