"""Du lieu MATCH dung chung cho ca 2 model: tai dataset, chuan hoa nhan, chia train/test.

Dataset: cnamuangtoun/resume-job-description-fit (cot resume_text, job_description_text, label),
8000 cap, chi 643 CV va 351 JD khac nhau.

- data/prepare_llm_data.py (LLM giai thich) -> split_by_resume_n
- data/prepare_ml_data.py  (ML TF-IDF)      -> split_random
"""
import random
from collections import defaultdict

from datasets import load_dataset

DATASET = "cnamuangtoun/resume-job-description-fit"
LABELS = ["Good Fit", "Potential Fit", "No Fit"]


def load_rows() -> list[dict]:
    """Gop moi split cua dataset; tu chia lai theo CV/JD ben duoi."""
    return [r for split in load_dataset(DATASET).values() for r in split]


def norm_label(raw: str) -> str:
    raw = raw.lower()
    if "no" in raw:
        return "No Fit"
    if "potential" in raw:
        return "Potential Fit"
    return "Good Fit"


def split_by_resume_n(rows: list, n_test: int) -> tuple[list, list]:
    """Cho data/prepare_llm_data.py. Gom theo CV, lay CV cho test den khi du n_test mau.
    Dung random toan cuc: goi random.seed(...) truoc de chia co dinh."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["resume_text"]].append(r)
    resumes = list(groups)
    random.shuffle(resumes)
    test, train = [], []
    for res in resumes:
        (test if len(test) < n_test else train).extend(groups[res])
    return train, test[:n_test]


def split_random(rows, test_frac=0.2, seed=42):
    """Chia ngau nhien tung mau, giu ti le nhan o ca 2 tap. Khong quan tam CV/JD trung giua train va test."""
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in rows:
        by_label[norm_label(r["label"])].append(r)
    train, test = [], []
    for label in LABELS:
        group = by_label[label]
        rng.shuffle(group)
        k = int(len(group) * test_frac)
        test += group[:k]
        train += group[k:]
    return train, test
