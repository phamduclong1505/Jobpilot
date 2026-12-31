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
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=12))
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
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=12))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools(log))
    assert res.final == "4" and log == [(2, 2)]
    assert "invalid arguments" in fake.calls[1]["messages"][-1]["content"]
    assert [e["ok"] for e in ctx.trace if e["kind"] == "tool"] == [False, True]


def test_unknown_tool_and_loop_guard(fake_llm):
    same = {"a": 1, "b": 1}
    fake_llm([tool_call("nope", {}), *[tool_call("add", same, f"c{i}") for i in range(3)], "ok"])
    log = []
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=12))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools(log))
    oks = [e["ok"] for e in ctx.trace if e["kind"] == "tool"]
    assert oks == [False, True, True, False]  # unknown tool; lan goi y het thu 3 bi chan
    assert len(log) == 2
    assert [e["blocked"] for e in ctx.trace if e["kind"] == "tool"] == [None, None, None, "repeat"]
    assert res.tool_stats["add"] == {"calls": 2, "failed": 0, "blocked": 1}
    assert [e["cum_tokens"] for e in ctx.trace if e["kind"] == "llm"] == [120, 240, 360, 480, 600]


def test_call_limit_is_counted_as_blocked(fake_llm):
    fake_llm([*[tool_call("add", {"a": i, "b": 0}, f"c{i}") for i in range(4)], "done"])
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=12))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools([]))
    assert res.tool_stats["add"] == {"calls": 3, "failed": 0, "blocked": 1}
    assert ctx.trace[-2]["blocked"] == "call_limit"


def test_budget_stops_and_summarizes(fake_llm):
    fake_llm([tool_call("add", {"a": i, "b": 1}, f"c{i}") for i in range(2)] + ["partial answer"])
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=2))
    with ctx.scope():
        res = run_react(ctx, "sys", "q", _tools([]))
    assert res.stopped == "max_steps" and res.final == "partial answer"
    assert any(e["kind"] == "stop" for e in ctx.trace)


def test_cost_budget(fake_llm):
    fake_llm([tool_call("add", {"a": i, "b": 1}, f"c{i}") for i in range(10)] + ["final"])
    ctx = RunContext(model="groq-gpt-oss", budget=Budget(max_steps=12, max_cost_usd=0.0025))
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


def test_match_ml_label_ft_explains(fake_llm, monkeypatch):
    """ML ra nhan + diem, model fine-tune chi giai thich."""
    from app import match as m, prompts

    class FakeClf:
        def p_fit(self, cv, jd):
            return 0.31

    monkeypatch.setattr(m, "classifier", lambda: FakeClf())
    fake = fake_llm(['{"matched_skills": ["Go"], "missing_skills": ["Kubernetes"], "reason": "lacks k8s"}'])
    res = m.match("cv", "jd")
    msgs = fake.calls[0]["messages"]
    assert msgs[0]["content"] == prompts.EXPLAIN_SYSTEM and "FIT LABEL: No Fit" in msgs[1]["content"]
    assert res == {"label": "No Fit", "score": 31, "matched_skills": ["Go"],
                   "missing_skills": ["Kubernetes"], "summary": "lacks k8s"}


def test_career_agent_end_to_end(fake_llm, fixture_index):
    from app.agent import career, memory
    fake_llm([
        tool_call("search_jobs", {"query": "rag vector database llm", "remote": True}),
        tool_call("shortlist", {"items": [{"job_id": "f04", "reason": "RAG work"},
                                          {"job_id": "does-not-exist"}]}, "c2"),
        tool_call("shortlist", {"items": [{"job_id": "f04", "reason": "RAG work"}]}, "c3"),
        "Shortlisted LLM Application Engineer @ Promptly",
    ])
    out = career.run("Python RAG engineer", "remote RAG jobs", "groq-gpt-oss", Budget(max_steps=12))
    assert out["stopped"] == "done"
    assert [s["job_id"] for s in out["shortlist"]] == ["f04"]
    assert [e["ok"] for e in out["trace"] if e["kind"] == "tool"] == [True, False, True]
    assert out["usage"]["llm_calls"] == 4
    assert any(m.kind == "episode" and "Promptly" in m.text for m in memory.all_items())


def test_explain_falls_back_when_model_fails(monkeypatch):
    from app import llm, match as m
    monkeypatch.setenv("EXPLAIN_MODEL", "jobpilot-ft")
    monkeypatch.setenv("EXPLAIN_FALLBACK_MODEL", "groq-gpt-oss")
    used = []

    def space_down(name, messages, tools=None, temperature=0.2):
        used.append(name)
        if name == "jobpilot-ft":
            raise TimeoutError("space is sleeping")
        return llm.Completion('{"matched_skills": ["Go"], "missing_skills": [], "reason": "ok"}', [])

    monkeypatch.setattr(llm, "complete", space_down)
    assert m.explain("cv", "jd", "Fit") == {"matched_skills": ["Go"], "missing_skills": [], "summary": "ok"}
    assert used == ["jobpilot-ft", "groq-gpt-oss"]


def test_explain_all_models_down_returns_empty(monkeypatch):
    from app import llm, match as m

    def down(*a, **kw):
        raise TimeoutError("down")

    monkeypatch.setattr(llm, "complete", down)
    assert m.explain("cv", "jd", "Fit") == {"matched_skills": [], "missing_skills": [], "summary": ""}


def test_final_turn_retries_when_model_calls_tool(monkeypatch):
    from app import llm
    from app.agent.core import Budget, RunContext, run_react
    script = [RuntimeError("400 tool_use_failed: Tool choice is none"), llm.Completion("Best job: X", [])]

    def fake(name, messages, tools=None, temperature=0.2):
        item = script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm, "complete", fake)
    res = run_react(RunContext(model="groq-gpt-oss", budget=Budget(max_steps=0)), "s", "u", [])
    assert (res.final, res.stopped) == ("Best job: X", "max_steps")
