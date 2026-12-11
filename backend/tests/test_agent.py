from pydantic import BaseModel

from app import llm
from app.agent.core import Budget, RunContext, Tool, run_react
from app.rag.answer import check_citations
from conftest import tool_call


class AddArgs(BaseModel):
    a: int
    b: int


def _tools(log):
    def add(x: AddArgs):
        log.append((x.a, x.b))
        return {"sum": x.a + x.b}
    return [Tool("add", "Add two ints", AddArgs, add, max_calls=3)]


def test_react_calls_tool_then_answers(fake_llm):
    fake = fake_llm([tool_call("add", {"a": 2, "b": 3}), "The sum is 5"])
    log = []
    ctx = RunContext(model="groq-gpt-oss")
    with ctx.scope():
        res = run_react(ctx, "sys", "add 2 and 3", _tools(log))
    assert res.final == "The sum is 5" and res.stopped == "done"
    assert log == [(2, 3)]
    tool_msg = fake.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and '"sum": 5' in tool_msg["content"]
    assert ctx.usage.tokens == 240  # 2 luot x 120 token


def test_invalid_args_are_returned_for_self_correction(fake_llm):
    fake = fake_llm([tool_call("add", {"a": "two"}), tool_call("add", {"a": 2, "b": 2}, "c2"), "4"])
    log = []
    ctx = RunContext(model="groq-gpt-oss")
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools(log))
    assert res.final == "4" and log == [(2, 2)]
    assert "invalid arguments" in fake.calls[1]["messages"][-1]["content"]
    assert [e["ok"] for e in ctx.trace if e["kind"] == "tool"] == [False, True]


def test_unknown_tool_and_loop_guard(fake_llm):
    same = {"a": 1, "b": 1}
    fake_llm([tool_call("nope", {}), *[tool_call("add", same, f"c{i}") for i in range(3)], "ok"])
    log = []
    ctx = RunContext(model="groq-gpt-oss")
    with ctx.scope():
        run_react(ctx, "sys", "q", _tools(log))
    oks = [e["ok"] for e in ctx.trace if e["kind"] == "tool"]
    assert oks == [False, True, True, False]  # unknown tool; lan goi y het thu 3 bi chan
    assert len(log) == 2


def test_budget_stops_and_summarizes(fake_llm):
    fake_llm([tool_call("add", {"a": i, "b": 1}, f"c{i}") for i in range(2)] + ["partial answer"])
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=2))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools([]))
    assert res.stopped == "max_steps" and res.final == "partial answer"
    assert any(e["kind"] == "stop" for e in ctx.trace)


def test_cost_budget(fake_llm):
    fake_llm([tool_call("add", {"a": i, "b": 1}, f"c{i}") for i in range(10)] + ["final"])
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_cost_usd=0.0025))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools([]))
    assert res.stopped == "max_cost"


def test_structured_output_retries_on_invalid(fake_llm):
    fake = fake_llm(['{"a": "x"}', 'here: {"a": 1, "b": 2}'])
    out = llm.structured("groq-gpt-oss", "sys", "u", AddArgs)
    assert out == AddArgs(a=1, b=2)
    assert "invalid" in fake.calls[1]["messages"][-1]["content"]


def test_citation_check():
    c = check_citations("Acme needs Go [J1]. Beta pays well [J9]. This sentence has no citation at all.", 2)
    assert c["cited"] == [1] and c["invalid"] == [9]
    assert len(c["uncited_sentences"]) == 1


def test_match_two_step_classifier_then_explain(fake_llm):
    from app import match_clf, prompts
    from app.match import match
    assert match_clf.available()
    fake = fake_llm(['{"matched_skills": ["Go"], "missing_skills": ["Kubernetes"], "reason": "ok",'
                     ' "label": "Good Fit", "score": 99}'])
    res = match("Built APIs with Go for 4 years.", "Requirements\n- Go\n- Kubernetes")
    label, score = match_clf.predict("Built APIs with Go for 4 years.", "Requirements\n- Go\n- Kubernetes")
    assert fake.calls[0]["messages"][0]["content"] == prompts.EXPLAIN_SYSTEM
    assert f"FIT LABEL: {label}" in fake.calls[0]["messages"][1]["content"]
    # nhan/diem LUON lay tu classifier, LLM co tu dien label/score cung bi bo qua
    assert res == {"label": label, "score": score, "matched_skills": ["Go"],
                   "missing_skills": ["Kubernetes"], "summary": "ok"}
    assert label in match_clf.LABELS and 0 <= score <= 100


def test_match_fallback_single_llm_call(fake_llm, monkeypatch):
    from app import match_clf, prompts
    from app.match import match
    monkeypatch.setattr(match_clf, "available", lambda: False)
    fake = fake_llm(['{"label": "Potential Fit", "score": 62, "matched_skills": ["Go"],'
                     ' "missing_skills": ["Kubernetes"], "reason": "ok"}'])
    res = match("cv", "jd")
    assert fake.calls[0]["messages"][0]["content"] == prompts.MATCH_SYSTEM
    assert res == {"label": "Potential Fit", "score": 62, "matched_skills": ["Go"],
                   "missing_skills": ["Kubernetes"], "summary": "ok"}


def test_match_fallback_sanitizes_bad_output(fake_llm, monkeypatch):
    from app import match_clf
    from app.match import match
    monkeypatch.setattr(match_clf, "available", lambda: False)
    fake_llm(['{"label": "Great", "score": 150}'])
    res = match("cv", "jd")
    assert res["score"] == 100 and res["label"] == "Good Fit" and res["missing_skills"] == []


def test_career_agent_end_to_end(fake_llm, fixture_index):
    from app.agent import career, memory
    fake_llm([
        tool_call("search_jobs", {"query": "rag vector database llm", "remote": True}),
        tool_call("shortlist", {"items": [{"job_id": "f04", "reason": "RAG work"},
                                          {"job_id": "does-not-exist"}]}, "c2"),
        tool_call("shortlist", {"items": [{"job_id": "f04", "reason": "RAG work"}]}, "c3"),
        "Shortlisted LLM Application Engineer @ Promptly",
    ])
    out = career.run("Python RAG engineer", "remote RAG jobs", "groq-gpt-oss")
    assert out["stopped"] == "done"
    assert [s["job_id"] for s in out["shortlist"]] == ["f04"]
    assert [e["ok"] for e in out["trace"] if e["kind"] == "tool"] == [True, False, True]
    assert out["usage"]["llm_calls"] == 4
    assert any(m.kind == "episode" and "Promptly" in m.text for m in memory.all_items())
