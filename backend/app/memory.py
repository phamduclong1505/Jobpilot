"""Bo nho dai han dung chung cho cac agent (luu trong bang Memory)."""
from datetime import datetime

from sqlmodel import Session, select

from .agent import Tool
from .db import Memory, engine


def all_memories() -> dict[str, str]:
    with Session(engine) as s:
        return {m.key: m.value for m in s.exec(select(Memory).order_by(Memory.key)).all()}


def set_memory(key: str, value: str) -> Memory:
    with Session(engine) as s:
        m = s.exec(select(Memory).where(Memory.key == key)).first() or Memory(key=key, value=value)
        m.value, m.updated_at = value, datetime.utcnow()
        s.add(m)
        s.commit()
        s.refresh(m)
        return m


def memory_block() -> str:
    mem = all_memories()
    if not mem:
        return "LONG-TERM MEMORY: (empty)"
    return "LONG-TERM MEMORY about the user:\n" + "\n".join(f"- {k}: {v}" for k, v in mem.items())


def remember(key: str, value: str) -> dict:
    set_memory(key.strip().lower().replace(" ", "_")[:60], value[:500])
    return {"ok": True}


REMEMBER_TOOL = Tool(
    remember,
    "Save a durable fact about the user (preference, target role, location, salary, "
    "constraint, important event). Overwrites the same key.",
    {"type": "object", "properties": {
        "key": {"type": "string", "description": "short snake_case key, e.g. preferred_location"},
        "value": {"type": "string"}},
     "required": ["key", "value"]},
)
