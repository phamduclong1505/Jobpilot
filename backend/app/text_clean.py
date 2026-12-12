"""Lam sach van ban CV/JD, dung chung giua luc tao du lieu train (data/prepare_ml_data.py,
data/prepare_llm_data.py) va luc chay that (app/match.py): model thay cung mot kieu van ban.

- Chuan hoa Unicode (NFKC), doi ky tu la (\\xa0, zero-width, gach noi / ngoac kep dac biet, dau cham dau dong).
- Tach tieu de dinh lien noi dung: "SkillsJava" -> "Skills\\nJava".
- Gop khoang trang va dong trong thua.
"""
import re
import unicodedata

# Tieu de muc hay gap trong CV cua dataset (dai truoc ngan de regex khop dai nhat)
HEADERS = sorted([
    "Professional Summary", "Executive Summary", "Career Overview", "Executive Profile", "Professional Profile",
    "Summary", "Profile", "Objective", "Career Objective", "Overview",
    "Skills", "Skill Highlights", "Core Qualifications", "Core Competencies", "Technical Skills", "Highlights",
    "Qualifications", "Experience", "Work Experience", "Professional Experience", "Work History",
    "Employment History", "Education", "Education and Training", "Certifications", "Certificates",
    "Accomplishments", "Achievements", "Awards", "Projects", "Languages", "Interests", "Activities",
    "Affiliations", "Additional Information", "Publications", "Presentations", "Volunteer Experience",
], key=len, reverse=True)
HEADER_RE = re.compile(r"^(" + "|".join(map(re.escape, HEADERS)) + r")(?=[A-Z0-9(])", re.MULTILINE)
CHAR_MAP = str.maketrans({
    "\xa0": " ", "​": "", "‌": "", "‍": "", "﻿": "", " ": " ", " ": " ",
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
    "‘": "'", "’": "'", "“": '"', "”": '"', "•": "-", "": "-",
})


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(CHAR_MAP)
    s = HEADER_RE.sub(r"\1\n", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r" *\n *", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()
