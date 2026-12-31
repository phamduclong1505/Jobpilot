"""Cham CV-JD 2 buoc (ml/HUONG_DAN.md, llm/HUONG_DAN.md):

1. Classifier ML (Random Forest, ml/train.py) tren 8 features offline (app/match_features.py)
   -> P(Fit); diem = 100 * P(Fit), nhan = Fit neu P(Fit) >= 0.5.
   Model: backend/models/match/ (ml/train.py ghi vao, vao git + Docker image):
   rf.joblib (sklearn) hoac lgbm.txt (ban LightGBM cu), + meta.json (skill vocab).
2. Model fine-tune (jobpilot-ft, llm/train_unsloth.py) chi GIAI THICH nhan do (prompts.EXPLAIN_SYSTEM,
   CV/JD cat EXPLAIN_MAX_CHARS ky tu giong llm/prepare_data.py).

Van ban duoc lam sach giong luc tao du lieu train (app/text_clean.py).
"""
import json
import logging
import os
import threading
from pathlib import Path

from . import llm, prompts
from .text_clean import clean_text

log = logging.getLogger(__name__)

EXPLAIN_MAX_CHARS = 4000  # = MAX_CHARS trong llm/prepare_data.py
MODEL_DIR = Path(os.getenv("MATCH_ML_DIR", Path(__file__).resolve().parents[1] / "models" / "match"))


def _str_list(x) -> list[str]:
    return [str(s) for s in x] if isinstance(x, list) else []


# ---------------- classifier ML ----------------

class Classifier:
    """Model + meta.json (ml/train.py) + Embedder bge-small; nap 1 lan, dung chung."""

    def __init__(self, model_dir: Path):
        from .match_features import FEATURE_NAMES, Embedder

        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        if meta.get("features") != FEATURE_NAMES:
            raise ValueError("meta.json features khac match_features.FEATURE_NAMES: train lai model")
        if not meta.get("skill_vocab"):
            raise ValueError("meta.json thieu skill_vocab")
        if (model_dir / "rf.joblib").exists():  # sklearn RandomForestClassifier (ml/train.py hien tai)
            import joblib
            rf = joblib.load(model_dir / "rf.joblib")
            self._predict = lambda X: rf.predict_proba(X)[:, 1]
        else:  # ban LightGBM boosting="rf" (lgbm.txt), predict ra thang P(Fit)
            import lightgbm as lgb
            booster = lgb.Booster(model_file=str(model_dir / "lgbm.txt"))
            self._predict = lambda X: booster.predict(X)
        self.vocab = set(meta["skill_vocab"])
        self.emb = Embedder()

    def p_fit(self, cv: str, jd: str) -> float:
        import pandas as pd
        from .match_features import FEATURE_NAMES, pair_features, sentences

        s_cv, s_jd = sentences(cv), sentences(jd)
        vecs = self.emb.embed(s_cv + s_jd)
        x = pair_features(cv, jd, vecs[:len(s_cv)], vecs[len(s_cv):], self.vocab)
        return float(self._predict(pd.DataFrame([x], columns=FEATURE_NAMES))[0])


_clf: Classifier | None = None
_clf_lock = threading.Lock()


def classifier() -> Classifier:
    global _clf
    if _clf is None:
        with _clf_lock:
            if _clf is None:
                _clf = Classifier(MODEL_DIR)
    return _clf


# ---------------- giai thich (model fine-tune) ----------------

def explain(resume: str, jd: str, label: str) -> dict:
    user = prompts.explain_user(resume[:EXPLAIN_MAX_CHARS], jd[:EXPLAIN_MAX_CHARS], label)
    data = {}
    # Space ZeroGPU hay ngu/het quota -> dung model du phong; ca hai loi thi van tra ve diem, khong co giai thich
    models = [os.getenv("EXPLAIN_MODEL", "jobpilot-ft"), os.getenv("EXPLAIN_FALLBACK_MODEL", "groq-gpt-oss")]
    for name in dict.fromkeys(models):
        try:
            out, _ = llm.chat_json(name, prompts.EXPLAIN_SYSTEM, user)
            if not isinstance(out, dict):
                raise ValueError("explanation is not a JSON object")
            data = out
            break
        except Exception:
            log.warning("explain model '%s' failed", name, exc_info=True)
    return {"matched_skills": _str_list(data.get("matched_skills")),
            "missing_skills": _str_list(data.get("missing_skills")),
            "summary": str(data.get("reason", ""))}


# ---------------- API ----------------

def match(resume: str, jd: str) -> dict:
    resume, jd = clean_text(resume), clean_text(jd)  # giong luc train (ml/prepare_data.py)
    p = classifier().p_fit(resume, jd)
    label = "Fit" if p >= 0.5 else "No Fit"
    return {"label": label, "score": int(round(100 * p)), **explain(resume, jd, label)}
