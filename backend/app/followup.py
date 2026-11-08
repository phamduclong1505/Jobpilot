"""Agent nhac follow-up: quet cac don ung tuyen, quyet dinh don nao can nhac
(qua lau khong phan hoi, sap phong van, offer sap het han...), tao Reminder kem email nhap.
Chay thu cong qua API hoac tu dong bang cron (APScheduler)."""
import json
from datetime import datetime, timedelta

from sqlmodel import Session, select

from .agent import Tool, run_agent
from .db import AgentRun, Application, Reminder, engine
from .memory import REMEMBER_TOOL, memory_block

SYSTEM = """You are a job-application follow-up assistant. Today is {today}.
Use list_applications to inspect the pipeline. Typical rules (adapt using memory):
- "applied" with no activity for >= 7 days: suggest a polite follow-up email to the recruiter.
- "interview": remind to prepare / send a thank-you note within 1 day after the interview.
- "offer": remind to respond before the deadline.
- "saved" for >= 5 days: remind to apply or archive.
- Skip applications that already have an open reminder or were active in the last 2 days.
For each one that needs action call create_reminder with a short message (Vietnamese) and a
ready-to-send email draft (in the language the job posting uses; default English).
Use remember for durable facts you learn (e.g. the user's follow-up preferences).
Finish with a 1-3 sentence summary in Vietnamese."""


def _days(dt: datetime | None) -> int | None:
    return (datetime.utcnow() - dt).days if dt else None


def list_applications(status: str = "") -> dict:
    with Session(engine) as s:
        q = select(Application)
        if status:
            q = q.where(Application.status == status)
        apps = s.exec(q).all()
        open_ids = {r.app_id for r in s.exec(select(Reminder).where(Reminder.done == False)).all()}  # noqa: E712
    return {"applications": [{
        "id": a.id, "company": a.company, "role": a.role, "status": a.status, "contact": a.contact,
        "days_since_activity": _days(a.last_activity_at or a.created_at),
        "days_since_applied": _days(a.applied_at),
        "next_follow_up": a.next_follow_up.date().isoformat() if a.next_follow_up else None,
        "notes": (a.notes or "")[:300], "has_open_reminder": a.id in open_ids,
    } for a in apps]}


def create_reminder(app_id: int, message: str, email_draft: str = "", due_in_days: int = 0) -> dict:
    with Session(engine) as s:
        if not s.get(Application, app_id):
            return {"error": "application not found"}
        if s.exec(select(Reminder).where(Reminder.app_id == app_id, Reminder.done == False)).first():  # noqa: E712
            return {"skipped": "open reminder already exists"}
        due = datetime.utcnow() + timedelta(days=max(0, int(due_in_days)))
        s.add(Reminder(app_id=app_id, message=message, email_draft=email_draft, due_at=due))
        s.commit()
    return {"ok": True}


TOOLS = [
    Tool(list_applications, "List tracked job applications with staleness info.", {
        "type": "object", "properties": {"status": {"type": "string", "description": "optional filter"}}}),
    Tool(create_reminder, "Create a follow-up reminder for one application.", {
        "type": "object", "properties": {
            "app_id": {"type": "integer"}, "message": {"type": "string"},
            "email_draft": {"type": "string"}, "due_in_days": {"type": "integer"}},
        "required": ["app_id", "message"]}),
    REMEMBER_TOOL,
]


def run_followup(model: str, trigger: str = "manual") -> dict:
    system = SYSTEM.format(today=datetime.utcnow().date().isoformat())
    out = run_agent(model, system, memory_block() + "\n\nReview my applications now.", TOOLS, max_steps=8)
    with Session(engine) as s:
        s.add(AgentRun(kind="followup", trigger=trigger, summary=out["final"], trace=json.dumps(out["trace"])))
        s.commit()
    return out
