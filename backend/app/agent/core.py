"""Agent runtime tu viet (khong framework).

- Tool: tham so khai bao bang Pydantic -> JSON schema cho LLM + validate dau vao.
  Sai tham so -> tra loi loi cho LLM tu sua (self-correction), khong lam sap vong lap.
- RunContext: ngan sach dung chung (so buoc, token, chi phi USD, thoi gian), trace, usage.
- run_react: vong lap ReAct (LLM -> tool calls -> observation -> ...), co:
  * gioi han so lan goi moi tool (quyen), chan goi lap lai y het (loop guard)
  * het ngan sach -> 1 luot "tong ket" khong tool de van tra ve cau tra loi (graceful degradation)
"""
from __future__ import annotations

import contextvars
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from .. import llm


class Tool:
    def __init__(self, name: str, description: str, args: type[BaseModel],
                 fn: Callable[[Any], Any], max_calls: int | None = None):
        self.name, self.description, self.args, self.fn, self.max_calls = name, description, args, fn, max_calls

    @property
    def schema(self) -> dict:
        params = _inline_refs(self.args.model_json_schema())
        params.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description,
                                                  "parameters": params}}

    def call(self, raw_args: str) -> Any:
        data = json.loads(raw_args or "{}")
        if isinstance(data, dict):  # model hay gui null cho tham so tuy chon
            data = {k: v for k, v in data.items() if v is not None}
        return self.fn(self.args.model_validate(data))


@dataclass
class Budget:
    max_steps: int = 4
    max_tokens: int = 80_000
    max_cost_usd: float = 0.05
    timeout_s: float = 180


class BudgetExceeded(Exception):
    pass


@dataclass
class RunContext:
    model: str
    budget: Budget = field(default_factory=Budget)
    trace: list[dict] = field(default_factory=list)
    usage: llm.Usage = field(default_factory=llm.Usage)
    steps: int = 0
    started: float = field(default_factory=time.time)

    def event(self, kind: str, **data):
        self.trace.append({"t": round(time.time() - self.started, 2), "kind": kind, **data})

    def check(self):
        b, u = self.budget, self.usage
        if self.steps >= b.max_steps:
            raise BudgetExceeded("max_steps")
        if u.tokens >= b.max_tokens:
            raise BudgetExceeded("max_tokens")
        if u.cost >= b.max_cost_usd:
            raise BudgetExceeded("max_cost")
        if time.time() - self.started >= b.timeout_s:
            raise BudgetExceeded("timeout")

    @contextmanager
    def scope(self):
        """Bao ca lan chay: moi lan goi LLM (ke ca ben trong tool) deu tinh vao ngan sach."""
        with llm.track_usage() as u:
            self.usage = u
            yield self

    def llm(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.2):
        """Moi luot LLM cua agent di qua day de ghi trace."""
        with llm.track_usage() as u:
            out = llm.complete(self.model, messages, tools, temperature)
        self.event("llm", tokens=out.prompt_tokens + out.completion_tokens,
                   cost=round(sum(c.cost for c in u.calls), 6), latency=round(out.latency, 2),
                   tool_calls=[c.name for c in out.tool_calls], content=out.content[:400],
                   cum_tokens=self.usage.tokens, cum_cost=round(self.usage.cost, 6))
        return out


@dataclass
class AgentResult:
    final: str
    stopped: str  # done|max_steps|max_tokens|max_cost|timeout
    messages: list[dict]
    tool_stats: dict = field(default_factory=dict)  # name -> {calls, failed, blocked}


MAX_OBS = 6000


def _assistant_msg(out: llm.Completion) -> dict:
    msg: dict = {"role": "assistant", "content": out.content or ""}
    if out.tool_calls:
        msg["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.name, "arguments": c.arguments}} for c in out.tool_calls]
    return msg


def run_react(ctx: RunContext, system: str, user: str, tools: list[Tool],
              messages: list[dict] | None = None, max_steps: int | None = None) -> AgentResult:
    by_name = {t.name: t for t in tools}
    schemas = [t.schema for t in tools]
    messages = messages or [{"role": "system", "content": system}, {"role": "user", "content": user}]
    calls_per_tool: Counter = Counter()
    seen: Counter = Counter()
    local_steps = 0
    stopped = "done"
    stats = {t.name: {"calls": 0, "failed": 0, "blocked": 0} for t in tools}
    while True:
        try:
            ctx.check()
            if max_steps is not None and local_steps >= max_steps:
                raise BudgetExceeded("max_steps")
        except BudgetExceeded as e:
            stopped = str(e)
            break
        ctx.steps += 1
        local_steps += 1
        try:
            out = ctx.llm(messages, schemas)
        except Exception as e:  # provider tu choi tool call sai schema -> bao lai de LLM tu sua
            if "tool_use_failed" not in str(e):
                raise
            ctx.event("tool_rejected", error=str(e)[:400])
            messages.append({"role": "user", "content": f"Your last tool call was rejected: {str(e)[:400]}. "
                                                        "Fix the arguments to match the tool schema and try again."})
            continue
        messages.append(_assistant_msg(out))
        if not out.tool_calls:
            return AgentResult(out.content, "done", messages, stats)

        # 1) kiem tra quyen/loop guard tuan tu (deterministic), 2) chay cac tool hop le song song
        plan = []
        for c in out.tool_calls:
            tool = by_name.get(c.name)
            sig = (c.name, c.arguments.strip())
            seen[sig] += 1
            err, blocked = None, None
            if not tool:
                err = ValueError(f"unknown tool '{c.name}'. Available: {list(by_name)}")
            elif tool.max_calls is not None and calls_per_tool[c.name] >= tool.max_calls:
                blocked = "call_limit"
                err = PermissionError(f"tool '{c.name}' call limit ({tool.max_calls}) reached")
            elif seen[sig] > 2:
                blocked = "repeat"
                err = RuntimeError("identical call repeated 3 times; change arguments or finish")
            else:
                calls_per_tool[c.name] += 1
            plan.append((c, tool, err, blocked))

        def _exec(c, tool, err):
            t0, cost = time.time(), 0.0
            try:
                if err:
                    raise err
                with llm.track_usage() as tu:  # LLM goi long trong tool (vd. match_resume)
                    try:
                        result, ok = tool.call(c.arguments), True
                    finally:
                        cost = tu.cost
            except ValidationError as e:
                result, ok = {"error": "invalid arguments", "details": e.errors(include_url=False)}, False
            except Exception as e:  # loi tool -> observation de LLM tu sua
                result, ok = {"error": f"{type(e).__name__}: {e}"}, False
            return result, ok, cost, time.time() - t0

        runnable = [p for p in plan if p[2] is None]
        if len(runnable) > 1:
            with ThreadPoolExecutor(max_workers=min(4, len(runnable))) as pool:
                futs = {id(p): pool.submit(contextvars.copy_context().run, _exec, p[0], p[1], None)
                        for p in runnable}
                done = {k: f.result() for k, f in futs.items()}
        else:
            done = {}

        for p in plan:
            c, tool, err, blocked = p
            result, ok, cost, dt = done[id(p)] if id(p) in done else _exec(c, tool, err)
            if not ok and not blocked:  # goi loi khong tinh vao max_calls -> LLM con luot de tu sua
                calls_per_tool[c.name] -= 1
            content = json.dumps(result, ensure_ascii=False, default=str)
            if c.name in stats:
                st = stats[c.name]
                st["calls"] += 0 if blocked else 1
                st["failed"] += 0 if ok or blocked else 1
                st["blocked"] += 1 if blocked else 0
            ctx.event("tool", name=c.name, args=_safe_json(c.arguments), ok=ok, blocked=blocked,
                      ms=round(dt * 1000), cost=round(cost, 6), result=content[:500])
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content[:MAX_OBS]})

    # het ngan sach: 1 luot cuoi khong tool de tong ket nhung gi da co
    ctx.event("stop", reason=stopped)
    messages.append({"role": "user", "content": "Budget exhausted. Stop calling tools and give your best "
                                                "final answer with what you already have."})
    for _ in range(2):
        try:
            out = ctx.llm(messages, None)
            return AgentResult(out.content, stopped, messages, stats)
        except Exception as e:
            ctx.event("final_failed", error=str(e)[:400])
            if "tool_use_failed" not in str(e):
                break
            # model van co goi tool du khong duoc phep -> nhac lai 1 lan
            messages.append({"role": "user", "content": "Tools are no longer available. Reply in plain text only."})
    return AgentResult(f"(stopped: {stopped})", stopped, messages, stats)


def _inline_refs(schema: dict) -> dict:
    """Thay $ref -> dinh nghia trong $defs (mot so provider tool-calling khong ho tro $ref)."""
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(dict(defs[node["$ref"].split("/")[-1]]))
            # bo "title" mo ta (chuoi), giu property ten "title" (dict)
            return {k: walk(v) for k, v in node.items() if not (k == "title" and isinstance(v, str))}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def _safe_json(s: str):
    try:
        return json.loads(s)
    except Exception:
        return s
