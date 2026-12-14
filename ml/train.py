"""Train classifier MATCH nhi phan: Random Forest tren 8 features offline, viet theo kieu scikit-learn. Theo ml/HUONG_DAN.md.

    pip install lightgbm scikit-learn pandas numpy
    python ml/build_features.py      # neu chua co ml/data/features/
    python ml/train.py               # chon tham so tren val, in ket qua val, luu model
    python ml/train.py --test        # chi chay 1 lan, khi da chot model: do them tren test

Nhan: Fit (Good Fit + Potential Fit) va No Fit. Diem match = 100 * P(Fit).
Random Forest = LGBMClassifier(boosting_type="rf"): cac cay doc lap, moi cay hoc tren 63.2% mau lay ngau nhien
va mot phan features, P(Fit) = trung binh cac cay.
- Class weight can bang (class_weight="balanced").
- Grid search: thu moi bo tham so trong PARAM_GRID (so cay co dinh, khong early stopping);
  chon bo co balanced accuracy cao nhat tren val (bang nhau thi lay AUC cao hon).
  RF lay trung binh nhieu cay nen chiu duoc cay sau: grid nghieng ve nhieu la, it mau/la.
- Model cuoi: train lai bo tham so da chon tren train+val (them du lieu, khong doi tham so).
Output (ml/data/model/, khong vao git):
- lgbm.txt: model dang goc cua LightGBM, doc lai KHONG can scikit-learn: lgb.Booster(model_file=...).predict -> P(Fit).
- meta.json: ten va thu tu features, nhan, tham so, so cay, ket qua, skill vocab (backend can de do skill).
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import ParameterGrid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
from app.match_features import FEATURE_NAMES  # noqa: E402

FEATURES = ROOT / "ml" / "data" / "features"
MODEL_DIR = ROOT / "ml" / "data" / "model"
LABELS = ["No Fit", "Fit"]  # 0, 1
FIT = {"Good Fit", "Potential Fit"}
SEED = 42
BASE_PARAMS = {"boosting_type": "rf", "n_estimators": 500, "subsample": 0.632, "subsample_freq": 1,
               "class_weight": "balanced", "random_state": SEED, "verbose": -1}
PARAM_GRID = {"num_leaves": [64, 256, 1024], "min_child_samples": [1, 2, 5, 20], "colsample_bytree": [0.5, 0.6, 0.75]}


def load(split: str) -> tuple[pd.DataFrame, np.ndarray]:
    path = FEATURES / f"{split}.csv"
    if not path.exists():
        sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python ml/build_features.py truoc.")
    df = pd.read_csv(path)
    return df[FEATURE_NAMES], df["label"].isin(FIT).astype(int).to_numpy()


def metrics(y: np.ndarray, p_fit: np.ndarray) -> dict:
    pred = (p_fit >= 0.5).astype(int)
    return {"bal_acc": balanced_accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "auc": roc_auc_score(y, p_fit), "recall": recall_score(y, pred, average=None).tolist(),
            "cm": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def show(name: str, r: dict) -> None:
    print(f"{name}: balanced acc {r['bal_acc']:.1%}, macro-F1 {r['macro_f1']:.3f}, AUC {r['auc']:.3f}, "
          f"recall Fit/No Fit {r['recall'][1]:.0%} / {r['recall'][0]:.0%}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true", help="do tren test (chi 1 lan, khi da chot model)")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    X_train, y_train = load("train")
    X_val, y_val = load("val")
    print(f"Random Forest, {BASE_PARAMS['n_estimators']} cay, {len(FEATURE_NAMES)} features: {', '.join(FEATURE_NAMES)}")

    best = None
    for grid in ParameterGrid(PARAM_GRID):
        model = lgb.LGBMClassifier(**BASE_PARAMS, **grid)
        model.fit(X_train, y_train)
        r = metrics(y_val, model.predict_proba(X_val)[:, 1])
        print(f"  {grid}: val balanced acc {r['bal_acc']:.1%}, AUC {r['auc']:.3f}")
        if best is None or (round(r["bal_acc"], 3), r["auc"]) > (round(best[1]["bal_acc"], 3), best[1]["auc"]):
            best = (grid, r)
    grid, r = best

    print(f"Chon: {grid}")
    show("val", r)
    print("Ma tran nham (dong = that, cot = du doan; No Fit / Fit):")
    print(np.array(r["cm"]))
    model = lgb.LGBMClassifier(**BASE_PARAMS, **grid).fit(pd.concat([X_train, X_val]), np.concatenate([y_train, y_val]))
    print(f"Model cuoi: train lai tren train+val ({len(X_train) + len(X_val)} mau)")
    gain = model.booster_.feature_importance("gain")
    print("Do quan trong (gain, %):")
    for n, g in sorted(zip(FEATURE_NAMES, gain / gain.sum()), key=lambda t: -t[1]):
        print(f"  {n:16s} {g:.1%}")

    meta = {"model": "random_forest", "features": FEATURE_NAMES, "labels": LABELS,
            "params": {**BASE_PARAMS, **grid}, "num_trees": BASE_PARAMS["n_estimators"], "val": r}
    if args.test:
        X_test, y_test = load("test")
        meta["test"] = metrics(y_test, model.predict_proba(X_test)[:, 1])
        show("TEST", meta["test"])

    vocab = FEATURES / "skill_vocab.json"
    meta["skill_vocab"] = json.loads(vocab.read_text(encoding="utf-8")) if vocab.exists() else None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_DIR / "lgbm.txt"))
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Model -> {(MODEL_DIR / 'lgbm.txt').relative_to(ROOT)}, {(MODEL_DIR / 'meta.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
