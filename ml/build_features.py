"""Tao bang 8 features offline cho classifier MATCH (train: ml/train.py). Theo ml/HUONG_DAN.md.

    python ml/prepare_data.py        # neu chua co ml/data/
    python ml/build_features.py

Luong:
1. Doc ml/data/{train,val,test}.jsonl (da lam sach, chia theo CV; ml/HUONG_DAN.md).
2. Vocab skill gom tu muc Skills cua CV tap TRAIN (khong nhin val/test) -> ml/data/features/skill_vocab.json.
3. Embedding moi cau CV/JD bang bge-small (onnxruntime, CPU). Cache: ml/data/cache/emb_bge_small.npz
   (lan dau ~10 phut, sau do vai giay).
4. Tinh features (logic: backend/app/match_features.py, dung chung voi backend) cho moi cap
   -> ml/data/features/{train,val,test}.csv (khong vao git, sinh lai duoc).
Khong goi LLM.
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

DATA = ROOT / "ml" / "data"
FEATURES = ROOT / "ml" / "data" / "features"
sys.stdout.reconfigure(encoding="utf-8")


def read(name: str) -> list[dict]:
    path = DATA / f"{name}.jsonl"
    if not path.exists():
        sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python ml/prepare_data.py truoc.")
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
    FEATURES.mkdir(parents=True, exist_ok=True)
    (FEATURES / "skill_vocab.json").write_text(json.dumps(sorted(vocab), ensure_ascii=False), encoding="utf-8")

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
