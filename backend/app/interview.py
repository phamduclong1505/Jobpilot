"""Phong van mo phong nhieu luot: lap ke hoach cau hoi tu JD, cham tung cau tra loi
co tinh ca lich su hoi thoai, co the hoi van (follow-up), cuoi buoi tong ket."""
import json

from . import llm

PLAN_SYSTEM = """You are a senior interviewer preparing a mock interview for the job description.
Return ONLY JSON: {{"questions": [{{"question": str, "type": "technical"|"behavioral"|"situational",
"focus": str (JD requirement it checks)}}]}} with exactly {n} questions, ordered from warm-up to hard.
Ground questions in the JD; where useful, reference the candidate's resume. Language: {lang}."""

TURN_SYSTEM = """You are conducting a mock interview. Job description:
{jd}

Candidate resume (may be empty):
{resume}

You will get the transcript so far and the candidate's latest answer.
Evaluate ONLY the latest answer (relevance, depth, correctness, structure e.g. STAR, communication).
Return ONLY JSON:
{{"score": integer 0-10, "feedback": str (2-4 sentences, concrete), "strengths": [str],
"improvements": [str], "sample_answer": str (a strong concise answer),
"follow_up": str or null (ONE probing follow-up question if the answer is vague/incomplete and
it is worth digging deeper, else null)}}
Language: {lang}."""

SUMMARY_SYSTEM = """You summarize a mock interview. Return ONLY JSON:
{{"overall_score": integer 0-100, "verdict": "Strong hire"|"Hire"|"Borderline"|"No hire",
"summary": str, "top_strengths": [str], "focus_areas": [str], "study_plan": [str]}}. Language: {lang}."""


def _transcript(turns: list[dict]) -> list[dict]:
    msgs = []
    for t in turns:
        msgs.append({"role": "assistant", "content": t["question"]})
        if t.get("answer") is not None:
            msgs.append({"role": "user", "content": t["answer"]})
    return msgs


def plan(model: str, jd: str, resume: str, n: int, lang: str) -> list[dict]:
    data = llm.chat_messages_json(model, [
        {"role": "system", "content": PLAN_SYSTEM.format(n=n, lang=lang)},
        {"role": "user", "content": f"JOB DESCRIPTION:\n{jd}\n\nRESUME:\n{resume[:3000]}"},
    ])
    return data["questions"][:n]


def grade(model: str, jd: str, resume: str, turns: list[dict], lang: str) -> dict:
    """turns: lich su, phan tu cuoi la cau vua tra loi."""
    system = TURN_SYSTEM.format(jd=jd[:5000], resume=resume[:2500], lang=lang)
    msgs = [{"role": "system", "content": system}, *_transcript(turns),
            {"role": "user", "content": "Evaluate my latest answer above and return the JSON."}]
    return llm.chat_messages_json(model, msgs)


def summarize(model: str, jd: str, turns: list[dict], lang: str) -> dict:
    lines = [f"Q: {t['question']}\nA: {t.get('answer')}\nScore: {t.get('score')}/10" for t in turns]
    return llm.chat_messages_json(model, [
        {"role": "system", "content": SUMMARY_SYSTEM.format(lang=lang)},
        {"role": "user", "content": f"JD:\n{jd[:3000]}\n\nTRANSCRIPT:\n" + "\n\n".join(lines)},
    ])


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False)
