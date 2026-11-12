"""Chunking co cau truc cho JD + contextual chunk.

1. Nhan dien heading cua JD (Requirements, Responsibilities, Benefits...) -> gan section cho tung dong.
2. Gom dong trong cung section thanh chunk <= max_chars (khong cat ngang bullet).
3. Them tien to ngu canh "title @ company | section" vao ban duoc index (Contextual Retrieval):
   chunk "5+ years Python" -> "Senior Backend Engineer @ Acme | requirements: 5+ years Python".
"""
import re
from dataclasses import dataclass

SECTION_PATTERNS = [
    ("requirements", r"requirements?|qualifications?|what you('|’)?ll (need|bring)|must[- ]haves?|"
                     r"who you are|skills( required)?|your profile|you have|experience required"),
    ("nice_to_have", r"nice[- ]to[- ]haves?|bonus( points)?|preferred( qualifications)?|plus(es)?"),
    ("responsibilities", r"responsibilities|what you('|’)?ll do|the role|your role|duties|your mission|"
                         r"day[- ]to[- ]day|you will"),
    ("benefits", r"benefits|perks|what we offer|why join us|compensation|we offer"),
    ("about", r"about (us|the company|the team)|who we are|company overview"),
]
_HEADING = [(name, re.compile(rf"^\s*(?:#+\s*)?(?:{p})\s*[:\-–]?\s*$", re.I)) for name, p in SECTION_PATTERNS]
_INLINE = [(name, re.compile(rf"^\s*(?:{p})\s*[:\-–]\s*(.+)$", re.I)) for name, p in SECTION_PATTERNS]
_BULLET = re.compile(r"^[\s\-*•·▪●◦]+|^\s*\d+[.)]\s+")


@dataclass
class ChunkData:
    ord: int
    section: str
    text: str
    ctx: str


def _section_of(line: str) -> tuple[str | None, str]:
    """(section, phan con lai cua dong) neu dong la heading, nguoc lai (None, line)."""
    if len(line) <= 60:
        for name, rx in _HEADING:
            if rx.match(line):
                return name, ""
    for name, rx in _INLINE:
        m = rx.match(line)
        if m and len(line.split(":")[0]) <= 40:
            return name, m.group(m.lastindex)
    return None, line


def split_sections(text: str) -> list[tuple[str, str]]:
    """Tra ve list (section, line)."""
    out, section = [], "other"
    for raw in re.split(r"\n+", text):
        line = _BULLET.sub("", raw).strip()
        if not line:
            continue
        sec, rest = _section_of(line)
        if sec:
            section = sec
            if not rest:
                continue
            line = rest.strip()
        out.append((section, line))
    return out


def _sentences(line: str, max_chars: int) -> list[str]:
    if len(line) <= max_chars:
        return [line]
    parts, buf = [], ""
    for s in re.split(r"(?<=[.;!?])\s+", line):
        if buf and len(buf) + len(s) + 1 > max_chars:
            parts.append(buf)
            buf = ""
        buf = f"{buf} {s}".strip()
    if buf:
        parts.append(buf)
    return [p[:max_chars] for p in parts]


def chunk_job(title: str, company: str, description: str, max_chars: int = 500,
              min_chars: int = 30) -> list[ChunkData]:
    lines = split_sections(description)
    chunks: list[ChunkData] = []
    buf, buf_sec = "", None

    def flush():
        nonlocal buf
        if len(buf) >= min_chars or (buf and not chunks):
            prefix = f"{title}" + (f" @ {company}" if company else "") + f" | {buf_sec}: "
            chunks.append(ChunkData(len(chunks), buf_sec, buf, prefix + buf))
        buf = ""

    for sec, line in lines:
        for piece in _sentences(line, max_chars):
            if buf and (sec != buf_sec or len(buf) + len(piece) + 2 > max_chars):
                flush()
            buf_sec = sec
            buf = f"{buf}; {piece}" if buf else piece
    if buf:
        flush()
    # chunk tieu de: giup truy van kieu "python backend remote" khop ca khi mo ta ngan
    head = f"{title}" + (f" @ {company}" if company else "")
    chunks.insert(0, ChunkData(0, "title", head, head))
    for i, c in enumerate(chunks):
        c.ord = i
    return chunks[:80]


def chunk_plain(text: str, max_chars: int = 350, min_chars: int = 25) -> list[str]:
    """Chunk don gian cho CV (khong co cau truc JD): moi bullet/cau du dai la 1 chunk."""
    lines = [_BULLET.sub("", ln).strip() for ln in re.split(r"[\n\r]+|(?<=[.;])\s+", text)]
    chunks, buf = [], ""
    for ln in filter(None, lines):
        if buf and len(buf) + len(ln) > max_chars:
            chunks.append(buf)
            buf = ""
        buf = f"{buf} {ln}".strip()
        if len(buf) >= 40:
            chunks.append(buf)
            buf = ""
    if buf:
        chunks.append(buf)
    return [c for c in chunks if len(c) >= min_chars][:80] or [text[:max_chars]]


def requirements_of(description: str) -> list[tuple[str, str]]:
    """(section, yeu cau) cua JD; JD khong co heading -> moi dong (tru benefits/about) la yeu cau."""
    lines = split_sections(description)
    req = [(sec, ln) for sec, ln in lines if sec in ("requirements", "nice_to_have")]
    if len(req) < 2:
        req = [("requirements", ln) for sec, ln in lines if sec not in ("benefits", "about")]
    out = []
    for sec, ln in req:
        out += [(sec, p) for p in _sentences(ln, 300) if len(p) >= 6]
    return out[:25]
