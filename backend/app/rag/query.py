"""Bien doi query truoc khi truy hoi.

- rewrite: chuan hoa query tu nhien ("tim viec python o nha, khong qua senior") thanh query
  giau tu khoa + trich bo loc metadata (remote, seniority, location) -> structured output.
- multi_query: sinh vai cach dien dat khac -> truy hoi rieng roi fuse (tang recall).
- hyde: Hypothetical Document Embeddings - sinh 1 JD gia dinh roi embed no thay cho query
  (query ngan va JD dai nam o vung khac nhau cua khong gian embedding).
"""
from typing import Literal

from pydantic import BaseModel, Field

from .. import llm


class Filters(BaseModel):
    remote: bool | None = Field(None, description="true if the user explicitly wants remote")
    seniority: list[Literal["intern", "junior", "mid", "senior", "lead"]] | None = None
    location: str | None = Field(None, description="country/city if explicitly required")


class Rewritten(BaseModel):
    query: str = Field(description="concise English keyword query: role + key skills")
    alternatives: list[str] = Field(default_factory=list, description="2-3 alternative phrasings")
    filters: Filters = Field(default_factory=Filters)


REWRITE_SYSTEM = """You turn a job seeker's request (any language) into a search query for an
English job-postings index. Keep only role, skills, domain words. Extract hard filters ONLY if
explicitly stated. Alternatives should use different but equivalent wording (synonyms, related titles)."""

HYDE_SYSTEM = """Write a short, realistic job posting (title, 3-5 responsibilities, 4-6 requirements)
that would perfectly match the search query. English, plain text, under 150 words."""


def rewrite(query: str, model: str | None = None) -> Rewritten:
    return llm.structured(model or llm.default_model("query"), REWRITE_SYSTEM, query, Rewritten)


def hyde(query: str, model: str | None = None) -> str:
    text, _ = llm.chat(model or llm.default_model("query"), HYDE_SYSTEM, query, temperature=0.3)
    return text
