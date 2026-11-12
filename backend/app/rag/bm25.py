"""Okapi BM25 tu viet (khong dung thu vien), co tokenizer giu nguyen token ky thuat (c++, c#, node.js).

score(q, d) = sum_t IDF(t) * tf(t,d) * (k1+1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))
IDF(t)      = ln(1 + (N - df + 0.5) / (df + 0.5))
"""
import math
import re
from collections import Counter

STOPWORDS = set("""a an and are as at be by for from has have in is it its of on or that the to was were will with
you your we our us they this these those can able must should would who what which when where how all any
experience years year strong good great work working team role job ability""".split())
_TOKEN = re.compile(r"[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9]+)*")
# chuan hoa vai bien the hay gap de BM25 bot "mu" tu vung
SYNONYMS = {"js": "javascript", "ts": "typescript", "k8s": "kubernetes", "postgres": "postgresql",
            "py": "python", "golang": "go", "llms": "llm", "nodejs": "node.js",
            "react.js": "react", "reactjs": "react", "vue.js": "vue", "vuejs": "vue"}


def _stem(t: str) -> str:
    """Stem toi gian: bo so nhieu tieng Anh, khong dong vao token ky thuat."""
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us")) and t.isalpha():
        return t[:-1]
    return t


def tokenize(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        t = t.rstrip(".")
        if t in STOPWORDS or len(t) < 2 and t not in ("c", "r"):
            continue
        out.append(SYNONYMS.get(t, _stem(t)))
    return out


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(d)) for d in docs]
        self.lens = [sum(tf.values()) for tf in self.tfs]
        self.n = len(docs)
        self.avgdl = (sum(self.lens) / self.n) if self.n else 0.0
        df: Counter = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # inverted index: chi cham diem doc co chua term cua query
        self.postings: dict[str, list[int]] = {}
        for i, tf in enumerate(self.tfs):
            for t in tf:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = {}
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tfs[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                out[i] = out.get(i, 0.0) + idf * f * (self.k1 + 1) / denom
        return out

    def search(self, query: str, k: int = 50, allowed: set[int] | None = None) -> list[tuple[int, float]]:
        sc = self.scores(query)
        items = ((i, s) for i, s in sc.items() if allowed is None or i in allowed)
        return sorted(items, key=lambda x: -x[1])[:k]
