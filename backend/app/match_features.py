"""8 features so sanh cap CV-JD cho classifier nhan MATCH (ml/HUONG_DAN.md muc 2), chay offline hoan toan
(KHONG goi LLM). Dung chung giua luc tao features (ml/build_features.py) va luc chay that.

Dau vao: van ban da lam sach (app/text_clean.py).
- Embedding: bge-small-en-v1.5 chay bang onnxruntime (CPU), cache theo hash van ban.
- Skill: do bang danh sach skill (vocab) gom tu muc Skills cua CV trong tap train (build_skill_vocab).
- So nam kinh nghiem (CV: cong cac khoang ngay thang; JD: "N+ years"): regex.
"""
import hashlib
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .text_clean import HEADERS

EMB_MODEL = "BAAI/bge-small-en-v1.5"

FEATURE_NAMES = [
    # tuong dong ngu nghia (embedding)
    "emb_cos_full",      # cosine giua embedding trung binh cac cau CV va cau JD
    "sent_cover_mean",   # trung binh, tren tung cau JD, cosine lon nhat voi 1 cau CV
    "sent_cover_frac",   # ti le cau JD co cau CV khop (cosine >= SENT_MATCH)
    # skill (do bang vocab)
    "skill_cover",       # so skill cua JD co trong CV / so skill cua JD
    "skill_jaccard",     # Jaccard giua skill CV va skill JD
    # kinh nghiem
    "cv_years",          # so nam kinh nghiem cua CV (cat 0..40)
    "years_gap",         # cv_years - min_years, cat [-10, 10] (0 neu JD khong yeu cau)
    # tu vung
    "word_overlap",      # ti le tu (khac nhau) cua JD co trong CV
]
SENT_MATCH = 0.75  # nguong khoi dau, chinh tren val


# ---------------- tach cau, token ----------------

def words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9+#.]*[a-z0-9+#]|[a-z]", text.lower())


def sentences(text: str, min_words: int = 3, max_words: int = 60) -> list[str]:
    """Tach theo dong va dau cau; cau qua dai thi cat thanh doan max_words tu."""
    out = []
    for part in re.split(r"[\n.;!?•]+|\s-\s", text):
        w = part.split()
        for i in range(0, len(w), max_words):
            chunk = w[i:i + max_words]
            if len(chunk) >= min_words:
                out.append(" ".join(chunk))
    return out or [text[:500]]


# ---------------- embedding (bge-small, onnxruntime) ----------------

class Embedder:
    """bge-small qua onnxruntime + tokenizers (khong can torch). Cache: dict hash -> vector."""

    def __init__(self, cache: dict[str, np.ndarray] | None = None, batch: int = 8):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(hf_hub_download(EMB_MODEL, "tokenizer.json"))
        self.tok.enable_truncation(256)
        # Tiet kiem RAM (Render free 512MB): batch nho, khong giu arena. Ket qua embedding khong doi.
        opts = ort.SessionOptions()
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self.sess = ort.InferenceSession(hf_hub_download(EMB_MODEL, "onnx/model.onnx"), opts,
                                         providers=["CPUExecutionProvider"])
        self.cache = cache if cache is not None else {}
        self.batch = batch

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode()).hexdigest()[:16]

    def _run(self, texts: list[str]) -> np.ndarray:
        enc = self.tok.encode_batch(texts)
        n = max(len(e.ids) for e in enc)
        ids = np.zeros((len(enc), n), dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, e in enumerate(enc):
            ids[i, :len(e.ids)] = e.ids
            mask[i, :len(e.ids)] = 1
        out = self.sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                   "token_type_ids": np.zeros_like(ids)})[0][:, 0]  # vector CLS
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

    def embed(self, texts: list[str], progress: bool = False) -> np.ndarray:
        todo = sorted({t for t in texts if self.key(t) not in self.cache}, key=len)  # do dai gan nhau -> nhanh
        for i in range(0, len(todo), self.batch):
            chunk = todo[i:i + self.batch]
            for t, v in zip(chunk, self._run(chunk)):
                self.cache[self.key(t)] = v.astype(np.float32)
            if progress and (i // self.batch) % 20 == 0:
                print(f"  embedding {i + len(chunk)}/{len(todo)}", flush=True)
        return np.stack([self.cache[self.key(t)] for t in texts])


# ---------------- skill ----------------

SKILL_HEADERS = {"skills", "skill highlights", "highlights", "core qualifications", "core competencies",
                 "technical skills", "qualifications"}
HEADER_SET = {h.lower() for h in HEADERS}
STOP = {"and", "or", "the", "of", "in", "to", "for", "with", "a", "an", "on", "at", "as", "by", "skills",
        "excellent", "strong", "good", "ability", "able", "knowledge", "experience", "proficient", "etc"}


def skill_section_items(cv: str) -> list[str]:
    """Cac muc trong phan Skills/Highlights/... cua CV (dong ngay sau tieu de, den tieu de ke tiep)."""
    items, inside = [], False
    for line in cv.split("\n"):
        low = line.strip().lower().rstrip(":")
        if low in HEADER_SET:
            inside = low in SKILL_HEADERS
            continue
        if inside:
            items += re.split(r"[,;|•\t]|\.{2,}|\s-\s|:", line)
    return items


def norm_phrase(s: str) -> str:
    return " ".join(words(s))


def build_skill_vocab(cvs: list[str], min_cvs: int = 3, max_words: int = 4) -> set[str]:
    """Skill = cum 1..max_words tu xuat hien trong muc Skills cua it nhat min_cvs CV (chi dung CV tap train)."""
    df = Counter()
    for cv in cvs:
        found = set()
        for it in skill_section_items(cv):
            p = norm_phrase(it)
            n = len(p.split())
            if 1 <= n <= max_words and len(p) >= 2 and not set(p.split()) <= STOP:
                found.add(p)
        df.update(found)
    return {p for p, c in df.items() if c >= min_cvs}


def skills_in(text: str, vocab: set[str], max_words: int = 4) -> set[str]:
    w = words(text)
    grams = {" ".join(w[i:i + n]) for n in range(1, max_words + 1) for i in range(len(w) - n + 1)}
    return grams & vocab


# ---------------- nam kinh nghiem ----------------

DATE = r"(?:(\d{1,2})/)?((?:19|20)\d{2})"
RANGE_RE = re.compile(DATE + r"\s*(?:to|-|–|until)\s*(?:" + DATE + r"|(present|current|now|date))", re.I)
YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")  # khong dung \b: "2017toCurrent" dinh chu
# "5+ years of (relevant ...) experience" / "experience: 3-5 years" (phai gan tu experience)
MIN_YEARS_RE = re.compile(
    r"(\d{1,2})\s*\+?\s*(?:-|to)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?)\b(?:\W+\w+){0,6}?\W+experience"
    r"|experience\W+(?:\w+\W+){0,6}?(\d{1,2})\s*\+?\s*(?:-|to)?\s*(?:\d{1,2}\s*)?\+?\s*(?:years?|yrs?)\b",
    re.I)


def cv_years(cv: str) -> float:
    """Tong so nam trong cac khoang ngay thang (gop khoang trung nhau). 'Present' = nam lon nhat trong CV."""
    years = [int(y) for y in YEAR_RE.findall(cv)]
    if not years:
        return 0.0
    present = max(years)
    spans = []
    for m1, y1, m2, y2, now in RANGE_RE.findall(cv):
        start = int(y1) + (int(m1 or 1) - 1) / 12
        end = present + 0.5 if now else int(y2) + (int(m2 or 12) - 1) / 12
        if 0 <= end - start <= 45:
            spans.append((start, end))
    total, cur_s, cur_e = 0.0, None, None
    for s, e in sorted(spans):
        if cur_e is None or s > cur_e:
            total += (cur_e - cur_s) if cur_e is not None else 0
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        total += cur_e - cur_s
    return min(total, 40.0)


def jd_min_years(jd: str) -> float | None:
    vals = [int(a or b) for a, b in MIN_YEARS_RE.findall(jd) if 0 < int(a or b) <= 30]
    return float(min(vals)) if vals else None


# ---------------- ghep features ----------------

def pair_features(cv: str, jd: str, cv_sent_emb: np.ndarray, jd_sent_emb: np.ndarray,
                  vocab: set[str]) -> np.ndarray:
    """cv_sent_emb / jd_sent_emb: embedding (da chuan hoa) cua sentences(cv) / sentences(jd)."""
    sim = jd_sent_emb @ cv_sent_emb.T                      # [cau JD x cau CV]
    best = sim.max(1)
    cv_mean = cv_sent_emb.mean(0)
    jd_mean = jd_sent_emb.mean(0)
    emb_cos = float(cv_mean @ jd_mean / (np.linalg.norm(cv_mean) * np.linalg.norm(jd_mean) + 1e-9))

    s_cv, s_jd = skills_in(cv, vocab), skills_in(jd, vocab)
    inter = len(s_cv & s_jd)
    skill_cover = inter / len(s_jd) if s_jd else 0.0
    jacc = inter / len(s_cv | s_jd) if s_cv | s_jd else 0.0

    yrs, need = cv_years(cv), jd_min_years(jd)
    w_cv, w_jd = set(words(cv)), set(words(jd))
    return np.array([
        emb_cos, float(best.mean()), float((best >= SENT_MATCH).mean()),
        skill_cover, jacc,
        yrs, float(np.clip(yrs - need, -10, 10)) if need is not None else 0.0,
        len(w_jd & w_cv) / max(len(w_jd), 1),
    ], dtype=np.float32)


@lru_cache(maxsize=1)
def default_cache_path() -> Path:
    return Path(__file__).resolve().parents[2] / "ml" / "data" / "cache" / "emb_bge_small.npz"
