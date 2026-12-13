"""LLM trich xuat co cau truc cho CV va JD (buoc 3 classifier Match, training/HUONG_DAN_ML.md muc 3.2).

Dung chung giua script tao data (data/extract_docs.py) va backend, de luc train va luc chay that giong nhau.
- LLM chi trich xuat; so nam kinh nghiem TINH BANG CODE tu positions (years_exp).
- Seniority / education la enum 0-4; thieu thong tin -> null, khong bia.
"""
from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel, Field, field_validator

from . import llm

MAX_CHARS = 12000  # CV trung vi ~5300 ky tu, JD ~2400: gan nhu khong cat

SCALES = """Scales:
- seniority: 0 = intern/student, 1 = junior/entry, 2 = mid, 3 = senior, 4 = lead/manager/director/head.
- education: 0 = none or not stated, 1 = vocational/associate/diploma, 2 = bachelor, 3 = master/MBA, 4 = PhD/doctorate."""

SKILL_RULES = """Skill rules:
- A skill is a concrete tool, technology, method, domain knowledge or certification (e.g. "python", "sql",
  "financial modeling", "autocad", "gaap", "project management", "cpr certification").
- Not skills: generic traits ("hard working", "team player"), job titles, company names, URLs, contact info.
- Lowercase, short canonical names (1-4 words), no duplicates. Copy only what the text supports; never invent."""


def _norm_skills(v: list[str]) -> list[str]:
    out = []
    for s in v:
        s = re.sub(r"\s+", " ", str(s).strip().lower().strip(".,;:"))
        if s and len(s) <= 60 and s not in out:
            out.append(s)
    return out



class Position(BaseModel):
    title: str
    start_year: int | None = None
    end_year: int | None = Field(None, description="null if the job is current (Present/Current/Now)")
    is_current: bool = False


class CVInfo(BaseModel):
    skills: list[str] = Field(default_factory=list)
    positions: list[Position] = Field(default_factory=list)
    seniority: int | None = Field(None, ge=0, le=4)
    domain: str | None = Field(None, description="industry / field, 1-4 words")
    education: int | None = Field(None, ge=0, le=4)
    stated_years: float | None = Field(None, ge=0, le=50,
                                       description="total years of experience the resume itself claims")

    @field_validator("domain")
    @classmethod
    def _domain(cls, v):
        return v.strip().lower() if v else v

    @field_validator("skills")
    @classmethod
    def _skills(cls, v):
        return _norm_skills(v)


class JDInfo(BaseModel):
    title: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    nice_skills: list[str] = Field(default_factory=list)
    min_years: float | None = Field(None, ge=0, le=30)
    seniority: int | None = Field(None, ge=0, le=4)
    domain: str | None = None
    min_education: int | None = Field(None, ge=0, le=4)

    @field_validator("domain", "title")
    @classmethod
    def _lower(cls, v):
        return v.strip().lower() if v else v

    @field_validator("required_skills", "nice_skills")
    @classmethod
    def _skills(cls, v):
        return _norm_skills(v)


CV_SYSTEM = f"""You extract structured facts from a resume. Output JSON only.

Fields:
- skills: every concrete skill the candidate lists or clearly uses.
- positions: every job/role in work history, in the order written. title as written; start_year/end_year as
  4-digit years from the dates shown. If the role is ongoing (Present/Current/Now/to date) set is_current=true
  and end_year=null. IMPORTANT: many dates in this data are truncated, e.g. "01/1", "1/1", "Jul'" -- these have
  NO year: use null. Only use a year when a full 4-digit year is written for that role. Do not include education or volunteer entries unless they are jobs.
- seniority: level of the candidate's most recent role.
- domain: the candidate's main industry/field.
- education: highest degree completed.
- stated_years: total years of professional experience the resume explicitly claims (e.g. "12+ years of
  experience" -> 12, "19 years of management" -> 19). null if no such statement.

{SCALES}

{SKILL_RULES}

Unknown -> null. Never guess numbers that are not in the text."""

JD_SYSTEM = f"""You extract structured requirements from a job description. Output JSON only.

Fields:
- title: the job title.
- required_skills: skills stated as required / must have / qualifications.
- nice_skills: skills stated as preferred / a plus / nice to have / desired. Do not repeat required ones.
- min_years: minimum years of experience required (e.g. "3-5 years" -> 3, "5+ years" -> 5). null if not stated.
- seniority: level of the role.
- domain: industry/field of the role.
- min_education: minimum degree required. null if not stated.

{SCALES}

{SKILL_RULES}

Unknown -> null. Never guess numbers that are not in the text."""


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def extract_cv(text: str, model: str) -> CVInfo:
    return llm.structured(model, CV_SYSTEM, f"RESUME:\n{text[:MAX_CHARS]}", CVInfo)


def extract_jd(text: str, model: str) -> JDInfo:
    return llm.structured(model, JD_SYSTEM, f"JOB DESCRIPTION:\n{text[:MAX_CHARS]}", JDInfo)


def present_year(cv_text: str) -> int | None:
    """'Present' = nam lon nhat xuat hien trong CV (giong match_features.cv_years; dataset khong co ngay chup)."""
    years = [int(y) for y in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", cv_text)]
    return max(years) if years else None


def years_exp(info: CVInfo, cv_text: str) -> float:
    """So nam kinh nghiem, cat 0..40. Tinh tu positions (gop khoang trung nhau; thieu nam bat dau -> bo vi tri);
    dataset hay cat nam ("01/1toCurrent") nen lay max voi stated_years (so nam CV tu ghi)."""
    return min(max(_years_from_positions(info, cv_text), info.stated_years or 0.0), 40.0)


def _years_from_positions(info: CVInfo, cv_text: str) -> float:
    now = present_year(cv_text)
    spans = []
    for p in info.positions:
        end = (now if p.is_current or p.end_year is None else p.end_year)
        if p.start_year is None or end is None:
            continue
        end += 0.5 if p.is_current else 0  # tinh nua nam cho viec dang lam
        if end == p.start_year:
            end += 0.5  # vd 2019-2019: viec ngan trong nam
        if 0 <= end - p.start_year <= 45:
            spans.append((float(p.start_year), float(end)))
    total, cs, ce = 0.0, None, None
    for s, e in sorted(spans):
        if ce is None or s > ce:
            total += (ce - cs) if ce is not None else 0
            cs, ce = s, e
        else:
            ce = max(ce, e)
    if ce is not None:
        total += ce - cs
    return total
