"""Du lieu fine-tune LLM GIAI THICH (llm/train_unsloth.py).

Tien xu ly (prepared_splits ben duoi, cung file): tai dataset, lam sach,
bo trung, chia theo CV 70/15/15 seed 42 -> cung cach chia CV voi ML (xem llm/HUONG_DAN.md).
Khong doc ml/data/, chay doc lap:

    python llm/prepare_data.py --teacher gemini-flash --sleep 7

Chon mau: trong moi tap, lay ngau nhien (seed 42) --n-train/--n-val/--n-test cap, khong can bang nhan.
Uu tien cap da co dap an teacher trong cache.

Moi dong llm/data/<split>.jsonl:
    messages: system = EXPLAIN_SYSTEM; user = CV + JD (cat MAX_CHARS) + nhan;
              assistant = JSON {matched_skills, missing_skills, reason} do teacher viet
    gold_label (Fit / No Fit), key (giong key ben ML)

Teacher: dap an luu vao llm/data/cache/teacher.jsonl theo key (khong vao git) -> khong bao gio goi lai.
429 -> cho roi thu lai; cho qua --max-wait -> het quota: dung, chay lai lenh de tiep tuc.
JSON hong / thieu truong -> bo mau do (lay mau ke tiep).
"""
import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "llm" / "data"
CACHE = DATA / "cache" / "teacher.jsonl"
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm, prompts  # noqa: E402
from app.text_clean import clean_text  # noqa: E402

# ---------- Tien xu ly + chia theo CV ----------
DATASET = "cnamuangtoun/resume-job-description-fit"
LABELS = ["Good Fit", "Potential Fit", "No Fit"]  # nhan goc dataset, chi dung de bo trung + chia
BINARY = {"Good Fit": "Fit", "Potential Fit": "Fit", "No Fit": "No Fit"}  # nhan dung de fine-tune
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def norm_label(raw: str) -> str:
    raw = raw.lower()
    if "no" in raw:
        return "No Fit"
    if "potential" in raw:
        return "Potential Fit"
    return "Good Fit"


def row_key(resume: str, jd: str) -> str:
    return hashlib.sha1((resume + "\x00" + jd).encode()).hexdigest()[:16]


def load_rows() -> list[dict]:
    from datasets import load_dataset

    return [r for split in load_dataset(DATASET).values() for r in split]


def dedup(rows: list[dict]) -> tuple[list[dict], int, int]:
    """Gop theo cap da lam sach. Tra ve (rows, so dong trung bo, so cap mau thuan bo)."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["resume"], r["jd"])].append(r)
    out, dup, conflict = [], 0, 0
    for g in groups.values():
        if len({r["label"] for r in g}) > 1:
            conflict += 1
            continue
        out.append(g[0])
        dup += len(g) - 1
    return out, dup, conflict


def split_by_resume(rows: list[dict]) -> dict[str, list[dict]]:
    """Chia theo CV, phan tang theo nhan chiem da so cua tung CV."""
    by_cv = defaultdict(list)
    for r in rows:
        by_cv[r["resume"]].append(r)
    strata = defaultdict(list)
    for cv, g in by_cv.items():
        strata[Counter(r["label"] for r in g).most_common(1)[0][0]].append(cv)

    rng = random.Random(SEED)
    assign = {}
    for label in LABELS:
        cvs = sorted(strata[label])
        rng.shuffle(cvs)
        n_val, n_test = round(len(cvs) * SPLITS["val"]), round(len(cvs) * SPLITS["test"])
        for i, cv in enumerate(cvs):
            assign[cv] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    out = {s: [] for s in SPLITS}
    for r in rows:
        out[assign[r["resume"]]].append(r)
    return out


def prepared_splits() -> dict[str, list[dict]]:
    """Tien xu ly dung chung cho ML va LLM: tai, lam sach, bo trung, chia theo CV.
    Tra ve {"train": [...], "val": [...], "test": [...]}, moi dong {key, resume, jd, label}."""
    raw = load_rows()
    rows = [{"key": row_key(r["resume_text"], r["job_description_text"]),
             "resume": clean_text(r["resume_text"]), "jd": clean_text(r["job_description_text"]),
             "label": norm_label(r["label"])} for r in raw]
    rows, dup, conflict = dedup(rows)
    print(f"{len(raw)} cặp gốc -> {len(rows)} cặp (bỏ {dup} dòng trùng, {conflict} cặp mâu thuẫn nhãn)")
    # Bo trung + chia theo 3 nhan goc (giong het ml/) roi moi gop: Good/Potential Fit -> Fit.
    splits = split_by_resume(rows)
    for part in splits.values():
        for r in part:
            r["label"] = BINARY[r["label"]]
    return splits


# ---------- Tao du lieu fine-tune ----------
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

    out = DATA / f"{split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:  # ghi lai ca file: tat dinh tu splits + cache
        for r in picked:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"llm/data/{split}.jsonl: {len(picked)}/{n} mẫu {dict(Counter(r['gold_label'] for r in picked))}")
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
