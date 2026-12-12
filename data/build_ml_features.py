"""Tao bang features cho classifier MATCH (KHONG train model). Theo training/de_xuat_classifier.md.

    python data/prepare_ml_data.py        # neu chua co data/ml/
    python data/build_ml_features.py

Luong:
1. Doc data/ml/{train,val,test}.jsonl (da lam sach, chia theo CV; training/HUONG_DAN_CHIA_DATA.md).
2. Vocab skill gom tu muc Skills cua CV tap TRAIN (khong nhin val/test).
3. Embedding moi cau CV/JD bang bge-small (onnxruntime, CPU). Cache: data/cache/emb_bge_small.npz
   (lan dau ~10 phut, sau do vai giay).
4. Tinh features (logic: backend/app/match_features.py, dung chung voi backend) cho moi cap
   -> data/features/{train,val,test}.csv (khong vao git, sinh lai duoc).

Hien moi co bo features KHONG can LLM (buoc 2 cua de xuat). Features tu LLM trich xuat (buoc 3) se them vao day.
Chi train model khi bo features da du.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.match_features import (FEATURE_NAMES, Embedder, build_skill_vocab, default_cache_path,  # noqa: E402
                                pair_features, sentences)

DATA = ROOT / "data" / "ml"
FEATURES = ROOT / "data" / "features"
sys.stdout.reconfigure(encoding="utf-8")


def read(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python data/prepare_ml_data.py truoc.")
    return [json.loads(line) for line in path.open(encoding="utf-8")]


# ---------------- embedding cache ----------------

def load_cache(path: Path) -> dict:
    if not path.exists():
        return {}
    z = np.load(path)
    return dict(zip(z["keys"].tolist(), z["vecs"]))


def save_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(cache)
    np.savez_compressed(path, keys=np.array(keys), vecs=np.stack([cache[k] for k in keys]))


def doc_sentence_embeddings(emb: Embedder, docs: set[str]) -> dict[str, np.ndarray]:
    sents = {d: sentences(d) for d in docs}
    allsents = [s for ss in sents.values() for s in ss]
    vecs = emb.embed(allsents, progress=True)
    out, i = {}, 0
    for d, ss in sents.items():
        out[d] = vecs[i:i + len(ss)]
        i += len(ss)
    return out


def main():
    t0 = time.time()
    splits = {s: read(s) for s in ("train", "val", "test")}

    vocab = build_skill_vocab(sorted({r["resume"] for r in splits["train"]}))
    print(f"Skill vocab (tu CV tap train): {len(vocab)} cụm", flush=True)

    cache_path = default_cache_path()
    emb = Embedder(load_cache(cache_path))
    docs = {r[k] for rows in splits.values() for r in rows for k in ("resume", "jd")}
    print(f"Embedding câu của {len(docs)} tài liệu (cache: {len(emb.cache)} câu)", flush=True)
    sent_emb = doc_sentence_embeddings(emb, docs)
    save_cache(cache_path, emb.cache)

    X = {}
    FEATURES.mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        X[s] = np.stack([pair_features(r["resume"], r["jd"], sent_emb[r["resume"]], sent_emb[r["jd"]], vocab)
                         for r in rows])
        with (FEATURES / f"{s}.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["key", "label", *FEATURE_NAMES])
            for r, x in zip(rows, X[s]):
                w.writerow([r["key"], r["label"], *[f"{v:.5g}" for v in x]])
    print(f"Features -> {FEATURES.relative_to(ROOT)}/ ({time.time() - t0:.0f}s): "
          + ", ".join(f"{s} {len(X[s])}" for s in X))

if __name__ == "__main__":
    main()
