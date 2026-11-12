"""LLM-as-judge cho cau tra loi RAG (tu viet, khong dung RAGAS).

faithfulness: tach cau tra loi thanh cac claim nguyen tu, kiem tra tung claim co duoc CONTEXT ho tro
              -> ti le claim duoc ho tro (chuan RAGAS, nhung minh bach tung buoc).
relevance:    cau tra loi co giai quyet cau hoi khong (1-5).
"""
from pydantic import BaseModel, Field


class Claim(BaseModel):
    claim: str
    supported: bool
    source: str | None = Field(None, description="J# supporting it, if any")


class Judgement(BaseModel):
    claims: list[Claim]
    relevance: int = Field(ge=1, le=5)
    refused: bool = Field(description="answer says the information is not available")


JUDGE_SYSTEM = """You evaluate an answer produced from retrieved job postings.
1. Split the ANSWER into atomic factual claims (ignore filler and the refusal sentence itself).
2. For each claim decide if the CONTEXT explicitly supports it (supported=true) - be strict.
3. relevance: 1-5, how well the answer addresses the QUESTION.
4. refused: true if the answer says it cannot find / does not know."""


def judge(question: str, context: str, answer: str, model: str | None = None) -> dict:
    from app import llm
    j = llm.structured(model or llm.default_model("judge"), JUDGE_SYSTEM,
                       f"QUESTION: {question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}", Judgement)
    n = len(j.claims)
    return {"faithfulness": (sum(c.supported for c in j.claims) / n) if n else 1.0, "n_claims": n,
            "unsupported": [c.claim for c in j.claims if not c.supported],
            "relevance": j.relevance, "refused": j.refused}
