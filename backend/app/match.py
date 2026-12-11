"""Cham CV-JD 2 buoc:
1. Classifier ML (match_clf) quyet dinh label + score.
2. LLM chi giai thich label do: matched/missing skills + reason (prompts.EXPLAIN_SYSTEM, dung
   DUNG prompt luc fine-tune trong data/prepare_llm_data.py de model fine-tune nhan dung dinh dang).
Chua co file classifier (app/models/match_clf.npz) -> quay ve cach cu: 1 lan goi LLM ra ca nhan.
"""
from . import llm, match_clf, prompts

LABELS = ("Good Fit", "Potential Fit", "No Fit")
EXPLAIN_MAX_CHARS = 4000  # giong luc tao du lieu fine-tune (data/prepare_llm_data.py)


def _label_of(score: int) -> str:
    return "Good Fit" if score >= 70 else "Potential Fit" if score >= 45 else "No Fit"


def _str_list(x) -> list[str]:
    return [str(s) for s in x] if isinstance(x, list) else []


def _explanation(data: dict) -> dict:
    return {"matched_skills": _str_list(data.get("matched_skills")),
            "missing_skills": _str_list(data.get("missing_skills")),
            "summary": str(data.get("reason", ""))}


def match(resume: str, jd: str, model: str | None = None) -> dict:
    model = model or llm.default_model("match")
    if match_clf.available():
        label, score = match_clf.predict(resume, jd)
        data, _ = llm.chat_json(model, prompts.EXPLAIN_SYSTEM,
                                prompts.explain_user(resume[:EXPLAIN_MAX_CHARS], jd[:EXPLAIN_MAX_CHARS], label))
        return {"label": label, "score": score, **_explanation(data)}

    data, _ = llm.chat_json(model, prompts.MATCH_SYSTEM, prompts.match_user(resume, jd))
    try:
        score = max(0, min(100, int(round(float(data.get("score", 0))))))
    except (TypeError, ValueError):
        score = 0
    label = data.get("label")
    if label not in LABELS:
        label = _label_of(score)
    return {"label": label, "score": score, **_explanation(data)}
