"""Schema: corpus tin tuyen dung (Job + Chunk), cache embedding, bo nho agent, lich su chay agent.
SQLite cho local/CI; Postgres + pgvector khi deploy (xem rag/vectorstore.py)."""
import os
from datetime import datetime

from sqlmodel import Field, Session, SQLModel, create_engine

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./jobpilot.db")
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
IS_POSTGRES = DATABASE_URL.startswith("postgres")


class Job(SQLModel, table=True):
    id: str = Field(primary_key=True)
    source: str = Field(index=True)
    title: str
    company: str = ""
    location: str = ""
    remote: bool = True
    seniority: str = ""  # intern|junior|mid|senior|lead|""
    tags: str = "[]"  # JSON
    url: str = ""
    description: str = ""
    posted_at: str = ""
    ingested_at: datetime = Field(default_factory=datetime.utcnow)


class Chunk(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    job_id: str = Field(index=True)
    ord: int = 0
    section: str = "other"  # requirements|responsibilities|nice_to_have|benefits|about|other
    text: str
    ctx: str  # text + ngu canh (title/company/section) -> dung de index


class EmbeddingCache(SQLModel, table=True):
    key: str = Field(primary_key=True)
    vector: str  # JSON


class MemoryItem(SQLModel, table=True):
    """Bo nho dai han co truy hoi ngu nghia. kind: preference|fact|episode."""
    id: int | None = Field(default=None, primary_key=True)
    kind: str = "fact"
    text: str
    created_at: datetime = Field(default_factory=datetime.utcnow)


class AgentRun(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    mode: str = "react"  # giu cot cu, chi con ReAct
    request: str = ""
    final: str = ""
    stopped: str = ""  # done|max_steps|budget|error
    result: str = "{}"  # JSON (shortlist, plan...)
    trace: str = "[]"  # JSON
    usage: str = "{}"  # JSON
    created_at: datetime = Field(default_factory=datetime.utcnow)


def init_db():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
        yield session
