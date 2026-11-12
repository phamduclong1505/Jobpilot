# Prompt dung chung voi pipeline fine-tune (data/prepare_data.py, eval/run_model_compare.py):
# dinh dang luc train va luc inference phai khop nhau.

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


def match_user(resume: str, jd: str) -> str:
    return f"RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{jd}"
