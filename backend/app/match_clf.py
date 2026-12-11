"""Classifier nhan MATCH (buoc 1 cua match): TF-IDF + logistic regression, chi numpy.

Train bang training/train_classifier.py (dung chung tokens/features o day de luc train va luc
chay bien doi van ban giong het nhau) -> app/models/match_clf.npz.
"""
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "match_clf.npz"
LABELS = ("Good Fit", "Potential Fit", "No Fit")


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]", text.lower())


class TfidfVectors:
    def __init__(self, vocab: dict[str, int], idf: np.ndarray):
        self.vocab, self.idf = vocab, idf

    def transform(self, docs: list[list[str]]) -> np.ndarray:
        X = np.zeros((len(docs), len(self.vocab)), dtype=np.float32)
        for r, d in enumerate(docs):
            for t, c in Counter(d).items():
                if t in self.vocab:
                    X[r, self.vocab[t]] = 1 + np.log(c)
        X *= self.idf
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        return X


def features(tf: TfidfVectors, pairs: list[tuple[str, str]]) -> np.ndarray:
    """pairs = [(resume, jd)]. R*J: tu co o CA HAI ben (tin hieu khop); R, J: noi dung tung ben."""
    rt = [tokens(r) for r, _ in pairs]
    jt = [tokens(j) for _, j in pairs]
    R, J = tf.transform(rt), tf.transform(jt)
    extra = np.array([[
        (R[i] * J[i]).sum(),                                          # cosine CV-JD
        len(set(rt[i]) & set(jt[i])) / (len(set(jt[i])) + 1),       # ti le tu JD co trong CV
        np.log1p(len(set(rt[i]))), np.log1p(len(set(jt[i]))),
    ] for i in range(len(pairs))], dtype=np.float32)
    return np.hstack([R * J * 10, R, J, extra])


CLIP = 5.0  # tu hiem trong du lieu train co sd ~ 0 -> khong chan thi logit no ra hang tram


def standardize(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return np.clip((X - mu) / sd, -CLIP, CLIP)


def softmax_proba(Xs: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    Z = Xs @ W + b
    P = np.exp(Z - Z.max(1, keepdims=True))
    return P / P.sum(1, keepdims=True)


def available() -> bool:
    return MODEL_PATH.exists()


@lru_cache(maxsize=1)
def _load():
    m = np.load(MODEL_PATH)
    tf = TfidfVectors({t: i for i, t in enumerate(m["vocab"].tolist())}, m["idf"])
    return tf, m["W"], m["b"], m["mu"], m["sd"]


def predict(resume: str, jd: str) -> tuple[str, int]:
    """-> (label, score 0-100). score = 100*P(Good) + 50*P(Potential)."""
    tf, W, b, mu, sd = _load()
    p = softmax_proba(standardize(features(tf, [(resume, jd)]), mu, sd), W, b)[0]
    return LABELS[int(p.argmax())], int(round(100 * p[0] + 50 * p[1]))
