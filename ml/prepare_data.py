"""Buoc 1 classifier Match (ml/HUONG_DAN.md): tai, lam sach, bo trung, chia theo CV -> ml/data/{train,val,test}.jsonl.
Xem ml/HUONG_DAN.md.

Dataset: cnamuangtoun/resume-job-description-fit (resume_text, job_description_text, label),
8000 cap, chi 643 CV va 351 JD khac nhau. Khong goi API, chay ~1 phut:

    python ml/prepare_data.py     # ghi ml/data/

Xu ly:
1. Lam sach van ban (backend/app/text_clean.py, dung chung voi backend): chuan hoa ky tu la (\\xa0, zero-width, gach noi dac biet...),
   tach tieu de dinh lien noi dung ("SkillsJava" -> "Skills\\nJava"), gop khoang trang.
2. Bo trung: cap CV-JD trung nhau giu 1; cap trung nhung nhan mau thuan -> bo het.
3. Chia THEO CV (khong CV nao nam o 2 tap), phan tang theo nhan chiem da so cua CV, seed 42:
   train ~70% / val ~15% / test ~15% so CV.

Output (ml/data/, khong vao git, sinh lai duoc): train.jsonl, val.jsonl, test.jsonl
Moi dong: {key, resume, jd, label}. key = sha1 cua cap CV-JD GOC (chua lam sach), on dinh
qua cac phien ban lam sach -> llm/prepare_data.py dung lai dap an teacher theo key.
"""
import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.text_clean import clean_text  # noqa: E402  (dung chung voi backend)

DATASET = "cnamuangtoun/resume-job-description-fit"
LABELS = ["Good Fit", "Potential Fit", "No Fit"]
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
    return split_by_resume(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "ml" / "data")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    args.out.mkdir(parents=True, exist_ok=True)
    for name, part in prepared_splits().items():
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        n_cv = len({r["resume"] for r in part})
        print(f"{name}.jsonl: {len(part)} cặp, {n_cv} CV {dict(Counter(r['label'] for r in part))}")


if __name__ == "__main__":
    main()
