"""Du lieu fine-tune LLM GIAI THICH (training/train_unsloth.py).

Tien xu ly GIONG ML (dung lai prepared_splits cua data/prepare_ml_data.py): tai dataset, lam sach,
bo trung, chia theo CV 70/15/15 seed 42 -> cung cach chia CV voi ML (xem training/HUONG_DAN_CHIA_DATA.md).
Khong doc data/ml/, chay doc lap:

    python data/prepare_llm_data.py --teacher gemini-flash --sleep 7

Chon mau: trong moi tap, lay ngau nhien (seed 42) --n-train/--n-val/--n-test cap, khong can bang nhan.
Uu tien cap da co dap an teacher trong cache.

Moi dong data/llm/<split>.jsonl:
    messages: system = EXPLAIN_SYSTEM; user = CV + JD (cat MAX_CHARS) + nhan;
              assistant = JSON {matched_skills, missing_skills, reason} do teacher viet
    gold_label, key (giong key ben ML)

Teacher: dap an luu vao data/cache/teacher.jsonl theo key (khong vao git) -> khong bao gio goi lai.
429 -> cho roi thu lai; cho qua --max-wait -> het quota: dung, chay lai lenh de tiep tuc.
JSON hong / thieu truong -> bo mau do (lay mau ke tiep).
"""
import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache" / "teacher.jsonl"
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm, prompts  # noqa: E402
from prepare_ml_data import prepared_splits  # noqa: E402

MAX_CHARS = 4000  # cat CV/JD cho vua context cua model nho (giong backend/app/match.py)
TEACHER_KEYS = ("matched_skills", "missing_skills", "reason")


class QuotaExhausted(Exception):
    pass


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def user_prompt(row: dict) -> str:
    return prompts.explain_user(row["resume"][:MAX_CHARS], row["jd"][:MAX_CHARS], row["label"])


def record(row: dict, target: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": prompts.EXPLAIN_SYSTEM},
            {"role": "user", "content": user_prompt(row)},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
        "gold_label": row["label"],
        "key": row["key"],
    }


def teacher_target(teacher: str, user: str, max_wait: float) -> dict:
    waited = 0.0
    while True:
        try:
            data, _ = llm.chat_json(teacher, prompts.EXPLAIN_SYSTEM, user)
            break
        except Exception as e:
            msg = str(e)
            if "429" not in msg:
                raise
            m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
            wait = (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3]) + 2) if m else 60
            if waited + wait > max_wait:
                raise QuotaExhausted(msg[:200]) from e
            print(f"  rate-limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
            waited += wait
    if not isinstance(data, dict) or not set(TEACHER_KEYS) <= data.keys():
        raise ValueError(f"teacher thieu truong: {sorted(data) if isinstance(data, dict) else type(data)}")
    return {k: data[k] for k in TEACHER_KEYS}


def build(split: str, pool: list[dict], n: int, cache: dict, args) -> bool:
    rows = list(pool)
    random.Random(42).shuffle(rows)
    rows.sort(key=lambda r: r["key"] not in cache)  # dap an co san truoc; sort on dinh giu thu tu ngau nhien

    picked, ok = [], True
    with CACHE.open("a", encoding="utf-8") as cf:
        for row in rows:
            if len(picked) >= n:
                break
            if row["key"] not in cache:
                try:
                    target = teacher_target(args.teacher, user_prompt(row), args.max_wait)
                except QuotaExhausted as e:
                    print(f"Het quota teacher ({e}). Chay lai lenh de tiep tuc.")
                    ok = False
                    break
                except Exception as e:
                    print(f"  teacher loi, bo qua mau {row['key']}: {str(e)[:120]}")
                    time.sleep(args.sleep)
                    continue
                time.sleep(args.sleep)  # ton trong rate limit cua goi free
                cache[row["key"]] = target
                cf.write(json.dumps({"key": row["key"], "target": target}, ensure_ascii=False) + "\n")
                cf.flush()
            picked.append(record(row, cache[row["key"]]))
            print(f"llm/{split}: {len(picked)}/{n}", flush=True)

    out = DATA / "llm" / f"{split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:  # ghi lai ca file: tat dinh tu ml/ + cache
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"data/llm/{split}.jsonl: {len(picked)}/{n} mẫu {dict(Counter(r['gold_label'] for r in picked))}")
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True, help="model trong backend/app/llm.py, vd gemini-flash")
    p.add_argument("--n-train", type=int, default=1200)
    p.add_argument("--n-val", type=int, default=150)
    p.add_argument("--n-test", type=int, default=150)
    p.add_argument("--sleep", type=float, default=2.0)
    p.add_argument("--max-wait", type=float, default=900, help="giay toi da cho 1 mau khi bi 429")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    cache = {r["key"]: r["target"] for r in read_jsonl(CACHE)}
    print(f"cache: {len(cache)} đáp án teacher")
    splits = prepared_splits()
    for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        if not build(split, splits[split], n, cache, args):
            return
    print("Done.")


if __name__ == "__main__":
    main()
