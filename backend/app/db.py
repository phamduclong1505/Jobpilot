import os
from datetime import datetime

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
    created_at: datetime = Field(default_factory=datetime.utcnow)


def init_db():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session
