"""Train classifier MATCH nhi phan: LightGBM tren 8 features offline, viet theo kieu scikit-learn. Theo ml/HUONG_DAN.md.

    pip install lightgbm scikit-learn pandas numpy
    python ml/build_features.py      # neu chua co ml/data/features/
    python ml/train.py               # chon tham so tren val, in ket qua val, luu model
    python ml/train.py --test        # chi chay 1 lan, khi da chot model: do them tren test

Nhan: Fit (Good Fit + Potential Fit) va No Fit. Diem match = 100 * P(Fit).
Can scikit-learn (may dev Windows chan DLL cua scikit-learn: chay o may khac).
- Class weight can bang (class_weight="balanced").
- Thu cac bo tham so trong PARAM_GRID, moi bo dung early stopping tren val; chon bo co balanced accuracy cao nhat tren val.
Output (ml/data/model/, khong vao git):
- lgbm.txt: model LightGBM dang goc, doc lai KHONG can scikit-learn: lgb.Booster(model_file=...).predict -> P(Fit).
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
BASE_PARAMS = {"n_estimators": 1000, "subsample": 0.8, "subsample_freq": 1, "reg_lambda": 1.0,
               "class_weight": "balanced", "random_state": SEED, "verbose": -1}
PARAM_GRID = {"num_leaves": [4, 8, 16], "learning_rate": [0.03, 0.1], "min_child_samples": [20, 100],
              "colsample_bytree": [0.7, 1.0]}
EARLY_STOP = 50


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
    print(f"{len(FEATURE_NAMES)} features: {', '.join(FEATURE_NAMES)}")

    best = None
    for grid in ParameterGrid(PARAM_GRID):
        model = lgb.LGBMClassifier(**BASE_PARAMS, **grid)
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        r = metrics(y_val, model.predict_proba(X_val)[:, 1])
        print(f"  {grid} cay {model.best_iteration_}: val balanced acc {r['bal_acc']:.1%}")
        if best is None or r["bal_acc"] > best[2]["bal_acc"]:
            best = (grid, model, r)
    grid, model, r = best

    print(f"Chon: {grid}, {model.best_iteration_} cay")
    show("val", r)
    print("Ma tran nham (dong = that, cot = du doan; No Fit / Fit):")
    print(np.array(r["cm"]))
    gain = model.booster_.feature_importance("gain", iteration=model.best_iteration_)
    print("Do quan trong (gain, %):")
    for n, g in sorted(zip(FEATURE_NAMES, gain / gain.sum()), key=lambda t: -t[1]):
        print(f"  {n:16s} {g:.1%}")

    meta = {"features": FEATURE_NAMES, "labels": LABELS, "params": {**BASE_PARAMS, **grid},
            "num_trees": model.best_iteration_, "val": r}
    if args.test:
        X_test, y_test = load("test")
        meta["test"] = metrics(y_test, model.predict_proba(X_test)[:, 1])
        show("TEST", meta["test"])

    vocab = FEATURES / "skill_vocab.json"
    meta["skill_vocab"] = json.loads(vocab.read_text(encoding="utf-8")) if vocab.exists() else None
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_DIR / "lgbm.txt"), num_iteration=model.best_iteration_)
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"Model -> {(MODEL_DIR / 'lgbm.txt').relative_to(ROOT)}, {(MODEL_DIR / 'meta.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
