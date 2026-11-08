import os
from datetime import datetime

from sqlalchemy import Boolean, String, inspect, text
from sqlmodel import Field, Session, SQLModel, create_engine

# Local: SQLite. Khi deploy: dat DATABASE_URL = chuoi ket noi Postgres cua Supabase/Neon.
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./jobpilot.db")
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)

STATUSES = ["saved", "applied", "interview", "offer", "rejected"]


class Application(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    company: str
    role: str
    url: str = ""
    status: str = "saved"
    score: int | None = None
    notes: str = ""
    jd: str = ""
    contact: str = ""
    source: str = ""
    applied_at: datetime | None = None
    next_follow_up: datetime | None = None
    last_activity_at: datetime = Field(default_factory=datetime.utcnow)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Reminder(SQLModel, table=True):
    """Nhac viec do agent follow-up tao ra."""
    id: int | None = Field(default=None, primary_key=True)
    app_id: int = Field(index=True)
    message: str
    email_draft: str = ""
    due_at: datetime = Field(default_factory=datetime.utcnow)
    done: bool = False
    created_at: datetime = Field(default_factory=datetime.utcnow)


class Memory(SQLModel, table=True):
    """Bo nho dai han cua agent: so thich, muc tieu, su kien quan trong cua nguoi dung."""
    id: int | None = Field(default=None, primary_key=True)
    key: str = Field(index=True, unique=True)
    value: str
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class AgentRun(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    kind: str  # job_search | followup
    trigger: str = "manual"  # manual | cron
    summary: str = ""
    trace: str = "[]"  # JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)


class InterviewSession(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    role: str = ""
    jd: str
    resume: str = ""
    model: str = ""
    plan: str = "[]"  # JSON list cau hoi du kien
    turns: str = "[]"  # JSON list {question, answer, score, feedback, ...}
    status: str = "active"  # active | done
    summary: str = ""  # JSON tong ket
    created_at: datetime = Field(default_factory=datetime.utcnow)


class EmbeddingCache(SQLModel, table=True):
    key: str = Field(primary_key=True)
    vector: str  # JSON


def _add_missing_columns():
    """create_all khong them cot cho bang cu -> ALTER TABLE cho DB tao tu phien ban truoc."""
    insp = inspect(engine)
    for table in SQLModel.metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        existing = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name not in existing:
                ddl = col.type.compile(engine.dialect)
                if isinstance(col.type, String):
                    ddl += " DEFAULT ''"
                elif isinstance(col.type, Boolean):
                    ddl += " DEFAULT FALSE"
                with engine.begin() as conn:
                    conn.execute(text(f'ALTER TABLE "{table.name}" ADD COLUMN "{col.name}" {ddl}'))


def init_db():
    SQLModel.metadata.create_all(engine)
    _add_missing_columns()


def get_session():
    with Session(engine) as session:
        yield session
