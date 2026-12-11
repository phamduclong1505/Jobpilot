"""Tao du lieu train/test cho classifier ML (training/train_classifier.py).

Dataset va cach chia: data/splits.py. Khong goi model nao, chay ~1 phut.

    python data/prepare_ml_data.py

Output (data/ml/, khong vao git, sinh lai duoc), chia ngau nhien 80/20 bang split_random:
    train.jsonl   6400 mau
    test.jsonl    1600 mau (CV/JD co the trung voi train)
Moi dong: {"key", "resume", "jd", "label"} (label da chuan hoa).
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from splits import load_rows, norm_label, split_random

OUT = Path(__file__).resolve().parent / "ml"
sys.stdout.reconfigure(encoding="utf-8")  # terminal Windows (cp1252) khong in duoc tieng Viet


def row_key(row) -> str:
    return hashlib.sha1((row["resume_text"] + "\x00" + row["job_description_text"]).encode()).hexdigest()[:16]


def write(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"key": row_key(r), "resume": r["resume_text"], "jd": r["job_description_text"],
                                "label": norm_label(r["label"])}, ensure_ascii=False) + "\n")
    print(f"{path.relative_to(OUT.parent)}: {len(rows)} mẫu {dict(Counter(norm_label(r['label']) for r in rows))}")


def main():
    train, test = split_random(load_rows())
    write(OUT / "train.jsonl", train)
    write(OUT / "test.jsonl", test)


if __name__ == "__main__":
    main()
