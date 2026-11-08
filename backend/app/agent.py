"""Vong lap agent toi gian dung OpenAI tool calling:
LLM -> (tool_calls?) -> chay tool -> tra ket qua -> lap lai, toi da max_steps."""
import inspect
import json
from typing import Callable

from . import llm


class Tool:
    def __init__(self, fn: Callable, description: str, parameters: dict):
        self.fn, self.name = fn, fn.__name__
        # Model hay gui null cho tham so tuy chon; Groq validate schema nghiem -> cho phep null
        required = set(parameters.get("required", []))
        for name, prop in parameters.get("properties", {}).items():
            if name not in required and isinstance(prop.get("type"), str):
                prop["type"] = [prop["type"], "null"]
        self.schema = {
            "type": "function",
            "function": {"name": self.name, "description": description, "parameters": parameters},
        }


def run_agent(model: str, system: str, user: str, tools: list[Tool], max_steps: int = 8) -> dict:
    by_name = {t.name: t for t in tools}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    trace = []
    for step in range(max_steps):
        msg = llm.chat_messages(model, messages, [t.schema for t in tools])
        calls = msg.tool_calls or []
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            **({"tool_calls": [{"id": c.id, "type": "function",
                                "function": {"name": c.function.name, "arguments": c.function.arguments}}
                               for c in calls]} if calls else {}),
        })
        if not calls:
            return {"final": msg.content or "", "trace": trace, "steps": step + 1}
        for c in calls:
            tool, args = by_name.get(c.function.name), {}
            try:
                args = json.loads(c.function.arguments or "{}")
                if not tool:
                    raise ValueError(f"unknown tool {c.function.name}")
                accepted = inspect.signature(tool.fn).parameters
                result = tool.fn(**{k: v for k, v in args.items() if k in accepted and v is not None})
            except Exception as e:  # loi tool duoc tra lai cho LLM tu sua
                result = {"error": str(e)}
            content = json.dumps(result, ensure_ascii=False, default=str)
            trace.append({"step": step + 1, "tool": c.function.name, "args": args,
                          "result_preview": content[:300]})
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content[:8000]})
    return {"final": "(dung lai: vuot so buoc toi da)", "trace": trace, "steps": max_steps}
