"""Plan-and-Execute tu viet.

1. Planner (structured output) chia yeu cau thanh <= 6 buoc, moi buoc co muc tieu + tool goi y.
2. Executor: moi buoc la 1 vong ReAct ngan (<= 5 luot), thay ket qua cac buoc truoc.
3. Buoc that bai (executor tra "FAILED:" hoac het luot) -> replan phan con lai (toi da 1 lan).
4. Synthesizer tong hop ket qua cac buoc thanh cau tra loi cuoi.
So voi ReAct thuan: it "lac de" hon o task nhieu buoc, de quan sat (plan la artifact ro rang).
"""
from pydantic import BaseModel, Field

from .. import llm
from .core import AgentResult, BudgetExceeded, RunContext, Tool, run_react


class PlanStep(BaseModel):
    goal: str = Field(description="one concrete, checkable sub-goal")
    tools: list[str] = Field(default_factory=list, description="tool names likely needed")


class Plan(BaseModel):
    steps: list[PlanStep] = Field(max_length=6)


PLANNER_SYSTEM = """You plan how an agent will fulfil a job seeker's request.
Available tools:
{tools}
Write the minimum number of steps (1-6). Each step must be doable with the tools.
Do not add steps the user did not ask for."""

REPLAN_SYSTEM = PLANNER_SYSTEM + """
Some steps are done (results below) and one failed. Plan ONLY the remaining steps, adapting to the failure."""

EXECUTOR_SYSTEM = """{base}

You are executing ONE step of a larger plan. Focus only on the CURRENT STEP.
When the step is done, reply with a short factual result (ids, numbers, names) for the next steps.
If it cannot be achieved, reply starting with "FAILED:" and why."""

SYNTH_SYSTEM = """{base}

Write the final answer to the user from the step results. Do not invent anything not in the results."""


def _tool_list(tools: list[Tool]) -> str:
    return "\n".join(f"- {t.name}: {t.description}" for t in tools)


def run_plan_execute(ctx: RunContext, base_system: str, user: str, tools: list[Tool],
                     max_replans: int = 1, step_turns: int = 5) -> AgentResult:
    tl = _tool_list(tools)
    ctx.check()
    plan = llm.structured(ctx.model, PLANNER_SYSTEM.format(tools=tl), user, Plan)
    steps = list(plan.steps) or [PlanStep(goal=user)]
    ctx.event("plan", steps=[s.model_dump() for s in steps])

    done: list[dict] = []
    replans, stopped, i = 0, "done", 0
    while i < len(steps):
        step = steps[i]
        history = "\n".join(f"{n}. {d['goal']} -> {d['result']}" for n, d in enumerate(done, 1)) or "(none)"
        sub_user = (f"OVERALL REQUEST:\n{user}\n\nPLAN:\n"
                    + "\n".join(f"{n}. {s.goal}" for n, s in enumerate(steps, 1))
                    + f"\n\nCOMPLETED STEPS:\n{history}\n\nCURRENT STEP ({i + 1}): {step.goal}")
        ctx.event("step_start", index=i + 1, goal=step.goal)
        res = run_react(ctx, EXECUTOR_SYSTEM.format(base=base_system), sub_user, tools, max_steps=step_turns)
        failed = res.stopped != "done" or res.final.strip().upper().startswith("FAILED")
        done.append({"goal": step.goal, "result": res.final[:1500], "failed": failed})
        ctx.event("step_end", index=i + 1, failed=failed, result=res.final[:300])
        if res.stopped not in ("done", "max_steps"):  # het ngan sach toan cuc -> dung
            stopped = res.stopped
            break
        if failed and replans < max_replans:
            replans += 1
            try:
                ctx.check()
            except BudgetExceeded as e:
                stopped = str(e)
                break
            results = "\n".join(f"- {d['goal']}: {'FAILED ' if d['failed'] else ''}{d['result']}" for d in done)
            new = llm.structured(ctx.model, REPLAN_SYSTEM.format(tools=tl),
                                 f"REQUEST:\n{user}\n\nRESULTS SO FAR:\n{results}", Plan)
            steps = steps[: i + 1] + list(new.steps)
            ctx.event("replan", steps=[s.model_dump() for s in new.steps])
        i += 1

    results = "\n\n".join(f"Step {n}: {d['goal']}\nResult: {d['result']}" for n, d in enumerate(done, 1))
    out = ctx.llm([{"role": "system", "content": SYNTH_SYSTEM.format(base=base_system)},
                   {"role": "user", "content": f"REQUEST:\n{user}\n\nSTEP RESULTS:\n{results}"}])
    return AgentResult(out.content, stopped, [])
