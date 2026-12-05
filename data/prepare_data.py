"""Tao dataset fine-tune cho tac vu MATCH tu dataset cong khai tren Hugging Face.

Dataset: cnamuangtoun/resume-job-description-fit (cot resume_text, job_description_text, label).
Dataset chi co nhan (Good/Potential/No Fit), nen ta dung model "teacher" (API) sinh phan
con lai (score, skills, reason), roi EP label = nhan goc de khong hoc sai.

Chay tu thu muc goc:
    pip install datasets openai python-dotenv
    python data/prepare_data.py --n-train 2000 --n-test 300 --teacher groq-gpt-oss

Output: data/train.jsonl, data/test.jsonl  (dinh dang chat "messages").
Script chay tiep duoc neu bi ngat (bo qua cac dong da co).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from datasets import load_dataset  # noqa: E402

from app import llm, prompts  # noqa: E402

OUT = ROOT / "data"
MAX_CHARS = 4000  # cat ngan de vua context cua model nho


def norm_label(raw: str) -> str:
    raw = raw.lower()
    if "no" in raw:
        return "No Fit"
    if "potential" in raw:
        return "Potential Fit"
    return "Good Fit"


def teacher_target(teacher: str, user: str, label: str) -> dict:
    hint = f"\n\nThe correct label is \"{label}\". Make score, skills and reason consistent with it."
    data, _ = llm.chat_json(teacher, prompts.MATCH_SYSTEM, user + hint)
    data["label"] = label
    return data


def build(rows, path: Path, teacher: str | None, sleep: float):
    done = sum(1 for _ in path.open(encoding="utf-8")) if path.exists() else 0
    with path.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            if i < done:
                continue
            label = norm_label(row["label"])
            user = prompts.match_user(
                row["resume_text"][:MAX_CHARS], row["job_description_text"][:MAX_CHARS]
            )
            if teacher:
                try:
                    target = teacher_target(teacher, user, label)
                except Exception as e:
                    print(f"[{i}] teacher error, skip: {e}")
                    target = {"label": label}
                time.sleep(sleep)  # ton trong rate limit cua goi free
            else:
                target = {"label": label}
            f.write(json.dumps({
                "messages": [
                    {"role": "system", "content": prompts.MATCH_SYSTEM},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)},
                ],
                "gold_label": label,
            }, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                print(f"{path.name}: {i}/{len(rows)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--teacher", default=None, help="ten model trong backend/app/llm.py, bo trong = chi dung nhan")
    p.add_argument("--sleep", type=float, default=2.0)
    args = p.parse_args()

    ds = load_dataset("cnamuangtoun/resume-job-description-fit")
    train = list(ds["train"])
    test = list(ds["test"]) if "test" in ds else []
    random.seed(42)
    random.shuffle(train)
    random.shuffle(test)
    if not test:  # neu dataset khong co split test thi tu chia
        test, train = train[: args.n_test], train[args.n_test:]

    build(train[: args.n_train], OUT / "train.jsonl", args.teacher, args.sleep)
    # Test KHONG can teacher: chi can nhan goc de cham accuracy.
    build(test[: args.n_test], OUT / "test.jsonl", None, 0)
    print("Done.")


if __name__ == "__main__":
    main()
