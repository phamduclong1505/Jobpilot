# Cac prompt nay cung duoc dung khi tao dataset fine-tune (data/prepare_data.py),
# nen dinh dang luc train va luc inference luon khop nhau.

PARSE_SYSTEM = """You extract structured data from a resume.
Return ONLY a JSON object with keys:
"name" (string), "title" (string), "years_experience" (number),
"skills" (list of strings), "experience" (list of {"company","role","summary"}),
"education" (list of strings).
Use only information present in the resume. Use empty values if missing."""

MATCH_SYSTEM = """You evaluate how well a resume fits a job description.
Return ONLY a JSON object with keys:
"label" (one of "Good Fit", "Potential Fit", "No Fit"),
"score" (integer 0-100),
"matched_skills" (list of strings),
"missing_skills" (list of strings),
"reason" (one or two sentences)."""

COVER_SYSTEM = """You write a concise, professional cover letter (max 250 words)
for the candidate, tailored to the job description.
Never invent experience that is not in the resume."""


def match_user(resume: str, jd: str) -> str:
    return f"RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{jd}"

MATCH_RAG_SYSTEM = """You evaluate how well a resume fits a job description.
You also receive RETRIEVED EVIDENCE: for each JD requirement, the resume passages that are
semantically closest (cosine similarity from embeddings). Use the evidence to judge each
requirement; low similarity usually means the requirement is not covered, but check meaning,
not just keywords (e.g. "PostgreSQL" covers "relational databases").
Return ONLY a JSON object with keys:
"label" (one of "Good Fit", "Potential Fit", "No Fit"),
"score" (integer 0-100),
"matched_skills" (list of strings),
"missing_skills" (list of strings),
"reason" (one or two sentences)."""
