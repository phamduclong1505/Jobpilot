"""Cham CV-JD: 1 lan goi LLM ra nhan, diem, matched/missing skills va ly do (prompts.MATCH_SYSTEM).

Classifier cu (TF-IDF) da bo. Classifier moi (ml/HUONG_DAN.md) se quyet dinh nhan + diem,
LLM chi giai thich (prompts.EXPLAIN_SYSTEM, giong luc fine-tune trong llm/prepare_data.py).
Van ban duoc lam sach giong luc tao du lieu train (app/text_clean.py).
"""
from . import llm, prompts
from .text_clean import clean_text

LABELS = ("Fit", "No Fit")
_LEGACY = {"Good Fit": "Fit", "Potential Fit": "Fit"}  # LLM doi khi van tra nhan 3 lop cu


def _label_of(score: int) -> str:
    return "Fit" if score >= 50 else "No Fit"


def _str_list(x) -> list[str]:
    return [str(s) for s in x] if isinstance(x, list) else []


def _explanation(data: dict) -> dict:
    return {"matched_skills": _str_list(data.get("matched_skills")),
            "missing_skills": _str_list(data.get("missing_skills")),
            "summary": str(data.get("reason", ""))}


def match(resume: str, jd: str, model: str | None = None) -> dict:
    model = model or llm.default_model("match")
    resume, jd = clean_text(resume), clean_text(jd)  # giong luc train (ml/prepare_data.py)
    data, _ = llm.chat_json(model, prompts.MATCH_SYSTEM, prompts.match_user(resume, jd))
    try:
        score = max(0, min(100, int(round(float(data.get("score", 0))))))
    except (TypeError, ValueError):
        score = 0
    label = data.get("label")
    label = _LEGACY.get(label, label)
    if label not in LABELS:
        label = _label_of(score)
    return {"label": label, "score": score, **_explanation(data)}
