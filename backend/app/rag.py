"""RAG cho cham diem CV-JD: chia chunk -> embedding -> voi moi yeu cau trong JD,
truy hoi doan CV gan nghia nhat -> dua bang chung vao LLM de cham."""
import re

from .embeddings import cosine, embed

# nguong cosine de quy doi ra 0-100 (embedding that va hashing co phan bo khac nhau)
RANGES = {"local-hash": (0.05, 0.45)}
DEFAULT_RANGE = (0.55, 0.85)


def chunk(text: str, max_len: int = 350, min_len: int = 25) -> list[str]:
    lines = [re.sub(r"^[\s\-*•·▪●\d.)]+", "", ln).strip() for ln in re.split(r"[\n\r]+|(?<=[.;])\s+", text)]
    chunks, buf = [], ""
    for ln in filter(None, lines):
        if len(buf) + len(ln) > max_len and buf:
            chunks.append(buf)
            buf = ""
        buf = f"{buf} {ln}".strip()
        if len(buf) >= 40:  # moi dong/yeu cau du dai la 1 chunk rieng
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c) >= min_len][:60] or [text[:max_len]]


def to_score(sim: float, backend: str) -> float:
    lo, hi = RANGES.get(backend, DEFAULT_RANGE)
    return max(0.0, min(1.0, (sim - lo) / (hi - lo))) * 100


def semantic_match(resume: str, jd: str, top_k: int = 2) -> dict:
    cv_chunks, jd_chunks = chunk(resume), chunk(jd)
    vecs, backend = embed(cv_chunks + jd_chunks)
    cv_vecs, jd_vecs = vecs[: len(cv_chunks)], vecs[len(cv_chunks):]
    reqs = []
    for req, jv in zip(jd_chunks, jd_vecs):
        sims = sorted(((cosine(jv, cv), i) for i, cv in enumerate(cv_vecs)), reverse=True)[:top_k]
        best = sims[0][0]
        reqs.append({
            "requirement": req,
            "similarity": round(best, 3),
            "score": round(to_score(best, backend)),
            "evidence": [cv_chunks[i] for _, i in sims],
        })
    semantic = round(sum(r["score"] for r in reqs) / len(reqs)) if reqs else 0
    return {"backend": backend, "semantic_score": semantic, "requirements": reqs}


def evidence_prompt(sem: dict) -> str:
    parts = []
    for n, r in enumerate(sem["requirements"], 1):
        ev = "\n".join(f"   - {e}" for e in r["evidence"])
        parts.append(f"{n}. JD: {r['requirement']}\n   similarity={r['similarity']}\n   CV evidence:\n{ev}")
    return "RETRIEVED EVIDENCE (JD requirement -> closest resume passages):\n" + "\n".join(parts)


def score_texts(resume: str, texts: list[str]) -> list[int]:
    """Diem do gan ngu nghia giua CV va tung van ban (vd. tin tuyen dung)."""
    cv_chunks = chunk(resume)
    vecs, backend = embed(cv_chunks + [t[:2000] for t in texts])
    cv_vecs, t_vecs = vecs[: len(cv_chunks)], vecs[len(cv_chunks):]
    out = []
    for tv in t_vecs:
        sims = sorted((cosine(tv, c) for c in cv_vecs), reverse=True)[:3]
        out.append(round(to_score(sum(sims) / len(sims), backend)))
    return out
