"""Features so sanh cap CV-JD cho classifier nhan MATCH (buoc 2 cua training/de_xuat_classifier.md:
KHONG goi LLM). Dung chung giua luc tao features (data/build_ml_features.py) va luc chay that, de hai ben
tinh features giong het nhau.

Dau vao: van ban da lam sach (app/text_clean.py).
- Embedding: bge-small-en-v1.5 chay bang onnxruntime (CPU), cache theo hash van ban.
- Skill: do bang danh sach skill (vocab) gom tu muc Skills cua CV trong tap train (build_skill_vocab).
- So nam kinh nghiem (CV: cong cac khoang ngay thang; JD: "N+ years"), cap bac va hoc van: regex / tu khoa.
"""
import hashlib
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from .text_clean import HEADERS

EMB_MODEL = "BAAI/bge-small-en-v1.5"

FEATURE_NAMES = [
    # A. tuong dong ngu nghia (embedding)
    "emb_cos_full",      # cosine giua embedding trung binh cac cau CV va cau JD
    "sent_cover_mean",   # trung binh, tren tung cau JD, cosine lon nhat voi 1 cau CV
    "sent_cover_p25",    # phan vi 25 cua cac gia tri tren (yeu cau "kem khop nhat")
    "sent_cover_frac",   # ti le cau JD co cau CV khop (cosine >= SENT_MATCH)
    # B. skill (do bang vocab)
    "skill_cover",       # so skill cua JD co trong CV / so skill cua JD
    "skill_missing",     # log(1 + so skill cua JD ma CV thieu)
    "jd_n_skills",       # log(1 + so skill cua JD)
    "skill_jaccard",     # Jaccard giua skill CV va skill JD
    # C. kinh nghiem, cap bac, hoc van
    "cv_years",          # so nam kinh nghiem cua CV (cat 0..40)
    "has_min_years",     # 1 neu JD yeu cau so nam
    "years_gap",         # cv_years - min_years, cat [-10, 10] (0 neu JD khong yeu cau)
    "years_short",       # 1 neu cv_years < min_years
    "seniority_gap",     # cap bac CV - cap bac JD (0 intern .. 4 lead/manager)
    "over_qualified",    # 1 neu seniority_gap >= 2
    "edu_gap",           # hoc van CV - hoc van toi thieu cua JD (0 neu JD khong yeu cau)
    "edu_short",         # 1 neu hoc van CV < yeu cau
    # D. tu vung va do dai
    "word_overlap",      # ti le tu (khac nhau) cua JD co trong CV
    "cv_len",            # log so tu CV
    "jd_len",            # log so tu JD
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

    def __init__(self, cache: dict[str, np.ndarray] | None = None, batch: int = 128):
        from huggingface_hub import hf_hub_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(hf_hub_download(EMB_MODEL, "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.sess = ort.InferenceSession(hf_hub_download(EMB_MODEL, "onnx/model.onnx"),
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


# ---------------- nam kinh nghiem, cap bac, hoc van ----------------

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


SENIORITY = [  # (cap, tu khoa); lay cap cao nhat tim thay
    (0, r"\bintern(ship)?\b|\btrainee\b"),
    (1, r"\bjunior\b|\bjr\.?\b|\bentry[- ]level\b|\bgraduate\b"),
    (3, r"\bsenior\b|\bsr\.?\b|\bexpert\b"),
    (4, r"\blead\b|\bmanager\b|\bprincipal\b|\bhead of\b|\bdirector\b|\bvp\b|\bvice president\b|\bchief\b"),
]


def seniority(text: str) -> int:
    lv = [lv for lv, pat in SENIORITY if re.search(pat, text, re.I)]
    return max(lv) if lv else 2  # khong thay tu khoa -> mid


EDU = [
    (4, r"\bph\.?d\b|\bdoctorate\b|\bdoctoral\b"),
    (3, r"\bmaster'?s?\b|\bmba\b|\bm\.s\.?\b|\bm\.sc\b|\bm\.a\.?\b"),
    (2, r"\bbachelor'?s?\b|\bb\.s\.?\b|\bb\.sc\b|\bb\.a\.?\b|\bb\.e\.?\b|\bb\.tech\b|\bundergraduate\b|\bdegree\b"),
    (1, r"\bassociate'?s? degree\b|\bdiploma\b|\bhigh school\b|\bged\b|\bcertificat"),
]


def edu_levels(text: str) -> list[int]:
    return [lv for lv, pat in EDU if re.search(pat, text, re.I)]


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
    sen_gap = seniority(cv[:3000]) - seniority(jd[:600])  # JD: phan dau (tieu de, vai tro)
    cv_edu, jd_edu = edu_levels(cv), edu_levels(jd)
    cv_e = max(cv_edu) if cv_edu else 0
    jd_e = min(jd_edu) if jd_edu else None

    w_cv, w_jd = set(words(cv)), set(words(jd))
    return np.array([
        emb_cos, float(best.mean()), float(np.percentile(best, 25)), float((best >= SENT_MATCH).mean()),
        skill_cover, math.log1p(len(s_jd - s_cv)), math.log1p(len(s_jd)), jacc,
        yrs, float(need is not None),
        float(np.clip(yrs - need, -10, 10)) if need is not None else 0.0,
        float(need is not None and yrs < need),
        float(sen_gap), float(sen_gap >= 2),
        float(cv_e - jd_e) if jd_e is not None else 0.0, float(jd_e is not None and cv_e < jd_e),
        len(w_jd & w_cv) / max(len(w_jd), 1), math.log1p(len(cv.split())), math.log1p(len(jd.split())),
    ], dtype=np.float32)


@lru_cache(maxsize=1)
def default_cache_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "cache" / "emb_bge_small.npz"
