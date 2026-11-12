import os
import sys
import tempfile
from pathlib import Path

# Phai dat truoc khi import app: DB tam + embedding offline -> test khong can mang/API key
_tmp = Path(tempfile.mkdtemp()) / "test.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_tmp.as_posix()}"
os.environ["EMBED_OFFLINE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

from app import llm  # noqa: E402
from app.db import init_db  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
init_db()


class FakeLLM:
    """LLM gia: tra lan luot cac Completion trong kich ban, ghi lai messages nhan duoc."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def __call__(self, name, messages, tools=None, temperature=0.2):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": tools})
        item = self.script.pop(0) if self.script else "done"
        if isinstance(item, llm.Completion):
            out = item
        else:
            out = llm.Completion(content=item, tool_calls=[], prompt_tokens=100, completion_tokens=20)
        llm._record(llm.Call(name, out.prompt_tokens, out.completion_tokens, 0.001, 0.0))
        return out


def tool_call(name, args, cid="c1"):
    import json
    return llm.Completion(content="", tool_calls=[llm.ToolCall(cid, name, json.dumps(args))],
                          prompt_tokens=100, completion_tokens=20)


@pytest.fixture
def fake_llm(monkeypatch):
    def make(script):
        f = FakeLLM(script)
        monkeypatch.setattr(llm, "complete", f)
        return f
    return make


@pytest.fixture(scope="session")
def fixture_index():
    from app.ingest import load_jsonl
    from app.rag.retriever import get_index
    load_jsonl(ROOT / "eval" / "fixtures" / "jobs.jsonl")
    return get_index()
