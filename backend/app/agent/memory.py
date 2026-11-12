"""Bo nho dai han co truy hoi ngu nghia (khong nhoi toan bo bo nho vao prompt).

kind: preference (so thich, rang buoc) | fact (thong tin ve nguoi dung) | episode (tom tat lan chay truoc).
- add: chong trung lap bang cosine (> DUP) -> cap nhat ban cu thay vi them moi.
- recall: top-k theo cosine voi query; preference luon duoc uu tien nhe.
"""
from sqlmodel import Session, select

from ..db import MemoryItem, engine
from ..rag.embeddings import embed

DUP = 0.92
KINDS = ("preference", "fact", "episode")


def all_items() -> list[MemoryItem]:
    with Session(engine) as s:
        return list(s.exec(select(MemoryItem).order_by(MemoryItem.created_at.desc())).all())


def add(text: str, kind: str = "fact") -> dict:
    text = text.strip()[:500]
    if kind not in KINDS:
        kind = "fact"
    items = [m for m in all_items() if m.kind == kind]
    with Session(engine) as s:
        if items:
            vecs, _ = embed([text] + [m.text for m in items])
            sims = vecs[1:] @ vecs[0]
            best = int(sims.argmax())
            if sims[best] > DUP:
                m = s.get(MemoryItem, items[best].id)
                m.text = text
                s.add(m)
                s.commit()
                return {"ok": True, "updated": m.id}
        m = MemoryItem(kind=kind, text=text)
        s.add(m)
        s.commit()
        s.refresh(m)
        return {"ok": True, "added": m.id}


def recall(query: str, k: int = 5, kinds: list[str] | None = None) -> list[dict]:
    items = [m for m in all_items() if not kinds or m.kind in kinds]
    if not items:
        return []
    vecs, _ = embed([query] + [m.text for m in items])
    sims = vecs[1:] @ vecs[0]
    scored = [(float(s) + (0.05 if m.kind == "preference" else 0.0), m) for s, m in zip(sims, items)]
    scored.sort(key=lambda x: -x[0])
    return [{"id": m.id, "kind": m.kind, "text": m.text, "score": round(s, 3)} for s, m in scored[:k]]


def delete(mid: int):
    with Session(engine) as s:
        m = s.get(MemoryItem, mid)
        if m:
            s.delete(m)
            s.commit()


def block(query: str, k: int = 6) -> str:
    mem = recall(query, k)
    if not mem:
        return "RELEVANT MEMORY: (none)"
    return "RELEVANT MEMORY (retrieved):\n" + "\n".join(f"- [{m['kind']}] {m['text']}" for m in mem)
