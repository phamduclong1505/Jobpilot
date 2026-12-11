"""Train classifier nhan MATCH (ML): TF-IDF + logistic regression, chi dung numpy.

Match chay 2 buoc: classifier nay quyet dinh label + score, LLM (train_unsloth.py) chi giai thich.
Du lieu: data/ml/ (tao bang data/prepare_ml_data.py truoc).

    python data/prepare_ml_data.py
    python training/train_classifier.py

Train tren data/ml/train.jsonl, do tren data/ml/test.jsonl 
-> eval/results/classifier/summary.md. Sau do train lai tren train + test (ca 8000 mau)
-> backend/app/models/match_clf.npz. Con so trong summary.md van la so do trung thuc tren test.

Bien doi van ban (tokens, TF-IDF, features) dung chung voi backend/app/match_clf.py.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.match_clf import LABELS, MODEL_PATH, TfidfVectors, features, softmax_proba, standardize, tokens  # noqa: E402

DATA = ROOT / "data" / "ml"

RESULTS = ROOT / "eval" / "results" / "classifier"
VOCAB = 5000
sys.stdout.reconfigure(encoding="utf-8")


def fit_tfidf(docs: list[list[str]]) -> TfidfVectors:
    df = Counter(t for d in docs for t in set(d))
    vocab = {t: i for i, (t, _) in enumerate(df.most_common(VOCAB))}
    idf = np.zeros(len(vocab), dtype=np.float32)
    for t, i in vocab.items():
        idf[i] = np.log((1 + len(docs)) / (1 + df[t])) + 1
    return TfidfVectors(vocab, idf)


class LogReg:
    """Softmax regression, can bang lop bang trong so mau."""

    def fit(self, X, y, epochs=300, lr=0.5, l2=1e-4):
        w_class = len(y) / (len(LABELS) * np.bincount(y, minlength=len(LABELS))).astype(np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Xs = standardize(X, self.mu, self.sd)
        self.W = np.zeros((X.shape[1], len(LABELS)), dtype=np.float32)
        self.b = np.zeros(len(LABELS), dtype=np.float32)
        Y = np.eye(len(LABELS), dtype=np.float32)[y]
        sw = w_class[y][:, None]
        for _ in range(epochs):
            P = self.proba_std(Xs)
            G = (P - Y) * sw / sw.sum()
            self.W -= lr * (Xs.T @ G + l2 * self.W)
            self.b -= lr * G.sum(0)
        return self

    def proba_std(self, Xs):
        return softmax_proba(Xs, self.W, self.b)

    def predict(self, X):
        return self.proba_std(standardize(X, self.mu, self.sd)).argmax(1)


def read(name: str) -> list[dict]:
    path = DATA / name
    if not path.exists():
        sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python data/prepare_ml_data.py truoc.")
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def labels_of(rows) -> np.ndarray:
    return np.array([LABELS.index(r["label"]) for r in rows])


def pairs_of(rows) -> list[tuple[str, str]]:
    return [(r["resume"], r["jd"]) for r in rows]


def fit(rows) -> tuple[TfidfVectors, LogReg]:
    tf = fit_tfidf([tokens(r) + tokens(j) for r, j in pairs_of(rows)])
    return tf, LogReg().fit(features(tf, pairs_of(rows)), labels_of(rows))


def report_line(name, y, p) -> str:
    recalls = [((p == k) & (y == k)).sum() / max((y == k).sum(), 1) for k in range(3)]
    f1s = []
    for k in range(3):
        prec = ((p == k) & (y == k)).sum() / max((p == k).sum(), 1)
        f1s.append(2 * prec * recalls[k] / (prec + recalls[k]) if prec + recalls[k] else 0)
    return (f"| {name} | {(y == p).mean():.1%} | {np.mean(recalls):.1%} | {np.mean(f1s):.3f} | "
            + " / ".join(f"{r:.0%}" for r in recalls) + " |")


def main():
    train, test = read("train.jsonl"), read("test.jsonl")
    tf, clf = fit(train)
    yte = labels_of(test)
    lines = [f"Train {len(train)} mẫu, test {len(test)} mẫu (chia ngẫu nhiên, CV/JD có thể trùng với train).",
             "Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%.", "",
             "| Model | Accuracy | Balanced acc | Macro-F1 | Recall Good / Potential / No |",
             "|---|---|---|---|---|",
             report_line("**TF-IDF + logistic regression**", yte, clf.predict(features(tf, pairs_of(test)))),
             report_line("Đoán ngẫu nhiên", yte, np.random.default_rng(0).integers(0, 3, len(yte)))]
    out = "\n".join(lines)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.md").write_text(out + "\n", encoding="utf-8")
    print(out)

    # Model cho app: cung cau hinh vua do, hoc tren toan bo 8000 mau.
    full = train + test
    tf, clf = fit(full)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    vocab = sorted(tf.vocab, key=tf.vocab.get)
    np.savez_compressed(MODEL_PATH, vocab=np.array(vocab), idf=tf.idf, W=clf.W, b=clf.b,
                        mu=clf.mu, sd=clf.sd, labels=np.array(LABELS))
    print(f"\nModel ({len(full)} mau) -> {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
