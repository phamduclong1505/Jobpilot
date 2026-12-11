"""Tao du lieu fine-tune LLM GIAI THICH cho tac vu MATCH (dataset va cach chia: data/splits.py).

Match chay 2 buoc: classifier (ML) quyet dinh nhan, LLM fine-tune chi GIAI THICH nhan do.
Vi vay train.jsonl dung prompts.EXPLAIN_SYSTEM: input = CV + JD + nhan goc cua dataset,
output = matched_skills, missing_skills, reason do model "teacher" (API) viet.
test.jsonl van dung prompts.MATCH_SYSTEM (chi nhan) de cham phan loai (eval/run_model_compare.py).

Chay tu thu muc goc:
    pip install datasets openai python-dotenv
    python data/prepare_llm_data.py --n-train 600 --n-test 300 --teacher groq-gpt-oss --fresh

Output: data/train.jsonl, data/test.jsonl  (dinh dang chat "messages").

- Train CAN BANG: n_train/3 mau moi nhan.
- Train va test tach theo CV: khong CV nao xuat hien o ca hai tap.
- Mau train chi duoc ghi khi teacher tra ve du JSON (matched/missing skills, reason). Gap 429 thi cho
  roi thu lai; het quota (cho qua --max-wait) -> dung, chay lai lenh (khong --fresh) hom sau
  de tiep tuc. Mau teacher loi kieu khac (JSON hong...) bi bo qua, lay mau du phong cung nhan.
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm, prompts  # noqa: E402
from splits import LABELS, load_rows, norm_label, split_by_resume_n  # noqa: E402

MAX_CHARS = 4000  # cat ngan de vua context cua model nho
TEACHER_KEYS = {"matched_skills", "missing_skills", "reason"}


class QuotaExhausted(Exception):
    pass


def row_key(row) -> str:
    return hashlib.sha1((row["resume_text"] + "\x00" + row["job_description_text"]).encode()).hexdigest()[:16]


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
    if not isinstance(data, dict) or not TEACHER_KEYS <= data.keys():
        raise ValueError(f"teacher thieu truong: {sorted(data) if isinstance(data, dict) else type(data)}")
    return {k: data[k] for k in ("matched_skills", "missing_skills", "reason")}


def explain_prompt(row) -> str:
    return prompts.explain_user(row["resume_text"][:MAX_CHARS], row["job_description_text"][:MAX_CHARS],
                                norm_label(row["label"]))


def record(row, target: dict, explain: bool) -> dict:
    """explain=True: mau train cho LLM giai thich; False: mau test cham nhan (MATCH_SYSTEM)."""
    label = norm_label(row["label"])
    if explain:
        system, user = prompts.EXPLAIN_SYSTEM, explain_prompt(row)
    else:
        system = prompts.MATCH_SYSTEM
        user = prompts.match_user(row["resume_text"][:MAX_CHARS], row["job_description_text"][:MAX_CHARS])
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
        ],
        "gold_label": label,
        "key": row_key(row),
    }


def build_train(pool: list, path: Path, n_train: int, teacher: str | None, sleep: float, max_wait: float):
    per_label = n_train // len(LABELS)
    by_label = defaultdict(list)
    for r in pool:
        by_label[norm_label(r["label"])].append(r)

    have = defaultdict(int)
    done_keys = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                done_keys.add(d["key"])
                have[d["gold_label"]] += 1

    with path.open("a", encoding="utf-8") as f:
        for label in LABELS:
            if len(by_label[label]) < per_label:
                print(f"[{label}] chi co {len(by_label[label])} mau < {per_label}")
            for row in by_label[label]:
                if have[label] >= per_label:
                    break
                if row_key(row) in done_keys:
                    continue
                if teacher:
                    try:
                        target = teacher_target(teacher, explain_prompt(row), max_wait)
                    except QuotaExhausted as e:
                        print(f"Het quota teacher ({e}). Chay lai lenh (khong --fresh) de tiep tuc.")
                        return False
                    except Exception as e:
                        print(f"  [{label}] teacher loi, bo qua mau: {str(e)[:120]}")
                        time.sleep(sleep)
                        continue
                    time.sleep(sleep)  # ton trong rate limit cua goi free
                else:
                    target = {"matched_skills": [], "missing_skills": [], "reason": ""}
                f.write(json.dumps(record(row, target, explain=True), ensure_ascii=False) + "\n")
                f.flush()
                have[label] += 1
                done_keys.add(row_key(row))
                print(f"{path.name}: {label} {have[label]}/{per_label}", flush=True)
    return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=600, help="tong so mau train, chia deu 3 nhan")
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--teacher", default=None, help="ten model trong backend/app/llm.py, bo trong = chi dung nhan")
    p.add_argument("--sleep", type=float, default=2.0)
    p.add_argument("--max-wait", type=float, default=900, help="giay toi da cho 1 mau khi bi 429")
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--fresh", action="store_true", help="xoa train/test cu, tao lai tu dau")
    args = p.parse_args()

    rows = load_rows()
    random.seed(42)
    train_pool, test = split_by_resume_n(rows, args.n_test)
    random.shuffle(train_pool)

    args.out.mkdir(parents=True, exist_ok=True)
    train_path, test_path = args.out / "train.jsonl", args.out / "test.jsonl"
    if args.fresh:
        train_path.unlink(missing_ok=True)
        test_path.unlink(missing_ok=True)
    elif train_path.exists():
        first = train_path.open(encoding="utf-8").readline()
        if first.strip() and "key" not in json.loads(first):
            sys.exit("train.jsonl la dinh dang cu (khong co 'key'): chay voi --fresh.")
        if first.strip() and json.loads(first)["messages"][0]["content"] != prompts.EXPLAIN_SYSTEM:
            sys.exit("train.jsonl dung prompt cu (khong phai EXPLAIN_SYSTEM): chay voi --fresh.")

    # Test KHONG can teacher: chi can nhan goc de cham accuracy. Ghi lai moi lan (re, tat dinh).
    with test_path.open("w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps(record(r, {"label": norm_label(r["label"])}, explain=False), ensure_ascii=False) + "\n")

    if build_train(train_pool, train_path, args.n_train, args.teacher, args.sleep, args.max_wait):
        print("Done.")


if __name__ == "__main__":
    main()
