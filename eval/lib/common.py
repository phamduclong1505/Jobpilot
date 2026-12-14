"""Khoi tao dung chung cho script eval: path, env, DB rieng cho fixture (khong dung DB that)."""
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
FIXTURES = EVAL / "fixtures"
README = EVAL / "README.md"


def setup(corpus: str = "fixtures", offline: bool = False):
    """corpus='fixtures' -> SQLite rieng nap tu fixtures/jobs.jsonl; 'main' -> DB cua app (backend/.env)."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / "backend" / ".env")
    if offline:
        os.environ["EMBED_OFFLINE"] = "1"
    if corpus == "fixtures":
        (EVAL / ".cache").mkdir(exist_ok=True)
        os.environ["DATABASE_URL"] = f"sqlite:///{(EVAL / '.cache' / 'fixtures.db').as_posix()}"
    elif os.environ.get("DATABASE_URL", "").startswith("sqlite:///./"):
        os.environ["DATABASE_URL"] = "sqlite:///" + (ROOT / "backend" / os.environ["DATABASE_URL"][12:]).as_posix()
    sys.path.insert(0, str(ROOT / "backend"))
    sys.path.insert(0, str(EVAL))
    from app.db import init_db
    init_db()
    if corpus == "fixtures":
        from app.ingest import load_jsonl
        load_jsonl(FIXTURES / "jobs.jsonl")


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_result(eval_name: str, markdown: str):
    """Ghi bang ket qua vao eval/README.md, thay doan giua <!-- results:<eval_name> --> va <!-- /results:<eval_name> -->."""
    start, end = f"<!-- results:{eval_name} -->", f"<!-- /results:{eval_name} -->"
    text = README.read_text(encoding="utf-8")
    if start not in text or end not in text:
        raise SystemExit(f"README thieu marker {start} ... {end}")
    body = f"Chạy ngày {date.today():%d/%m/%Y}.\n\n{markdown.strip()}"
    head, rest = text.split(start, 1)
    README.write_text(f"{head}{start}\n{body}\n{end}{rest.split(end, 1)[1]}", encoding="utf-8")
    print(f"-> eval/README.md (results:{eval_name})")
