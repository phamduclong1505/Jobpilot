"""Cham CV-JD bang 1 lan goi LLM, dung DUNG prompt luc fine-tune (prompts.MATCH_SYSTEM / match_user)
de model fine-tune nhan dung dinh dang da hoc."""
from . import llm, prompts

LABELS = ("Good Fit", "Potential Fit", "No Fit")


def _label_of(score: int) -> str:
    return "Good Fit" if score >= 70 else "Potential Fit" if score >= 45 else "No Fit"


def _str_list(x) -> list[str]:
    return [str(s) for s in x] if isinstance(x, list) else []


def match(resume: str, jd: str, model: str | None = None) -> dict:
    data, _ = llm.chat_json(model or llm.default_model("match"),
                            prompts.MATCH_SYSTEM, prompts.match_user(resume, jd))
    try:
        score = max(0, min(100, int(round(float(data.get("score", 0))))))
    except (TypeError, ValueError):
        score = 0
    label = data.get("label")
    if label not in LABELS:
        label = _label_of(score)
    return {"label": label, "score": score,
            "matched_skills": _str_list(data.get("matched_skills")),
            "missing_skills": _str_list(data.get("missing_skills")),
            "summary": str(data.get("reason", ""))}
