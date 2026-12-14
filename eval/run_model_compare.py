"""So sanh cac model quyet dinh NHAN match (nhi phan: Fit / No Fit), tren cung tap test: classifier ML (LightGBM, ml/)
va cac LLM. LLM van tra 3 nhan (prompt MATCH_SYSTEM cua app); khi cham, Good Fit + Potential Fit -> Fit (giong ml/).

    python eval/run_model_compare.py --models groq-gpt-oss-20b --per-label 20       # tap can bang
    python eval/run_model_compare.py --models groq-gpt-oss-20b --per-label 20 --report-only

ML (offline, khong goi LLM): model ml/data/model/lgbm.txt + meta.json (python ml/train.py), features ml/data/features/test.csv
(python ml/build_features.py), ghep theo key. Chi can lightgbm (khong can scikit-learn). Khong co model -> bo qua dong ML.
ML duoc cham tren cung tap con voi LLM, va them 1 dong tren toan bo tap test.

Du lieu: goi prepared_splits() cua ml/prepare_data.py (lam sach, bo trung, chia theo CV 70/15/15,
seed 42; xem ml/HUONG_DAN.md).
- Tap test: tap "test" chung (1119 cap, 97 CV), xao tron co dinh (seed 42).
- LLM nhan prompt MATCH_SYSTEM dung tu van ban da lam sach (cat 4000 ky tu).

--per-label N: tap con N mau dau tien moi nhan (theo thu tu da xao tron) cho LLM; khong co -> --limit mau dau.
Du doan LLM luu theo key (hash cap CV+JD goc), khong theo vi tri; dung lai duoc giua --limit va --per-label.

LLM chay duoc qua nhieu ngay: moi du doan ghi ngay vao eval/results/model_compare/predictions.jsonl;
lan sau bo qua mau da xong (loi goi model thi chay lai). Het quota (429 cho qua --max-wait)
-> dung model do, chay lai lenh hom sau. --fresh: xoa du doan LLM cu.

jobpilot-ft (Qwen fine-tune) khong so o day: no duoc train de GIAI THICH nhan cho san (prompts.EXPLAIN_SYSTEM),
khong phai de tu phan loai.

Metric (tren 2 nhan): balanced accuracy (trung binh recall 2 nhan; doan bua / luon doan 1 nhan ~50%), macro-F1,
accuracy, JSON hop le, do tre, chi phi; ma tran nham lan -> eval/results/model_compare/summary.md.
"""
import argparse
import csv
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "ml"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm, prompts  # noqa: E402
from prepare_data import prepared_splits  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # terminal Windows (cp1252) khong in duoc tieng Viet

LABELS = ["Good Fit", "Potential Fit", "No Fit"]
BIN = ["Fit", "No Fit"]  # nhan khi cham
OTHER = "(khac/loi)"  # JSON hong, label la
RESULTS = ROOT / "eval" / "results" / "model_compare"
PREDS = RESULTS / "predictions.jsonl"
MAX_CHARS = 4000  # cat CV/JD trong prompt LLM (giong backend/app/match.py)
ML_MODEL = ROOT / "ml" / "data" / "model"
ML_FEATURES = ROOT / "ml" / "data" / "features" / "test.csv"
ML_NAME = "LightGBM (ML offline)"


def load_data() -> list[dict]:
    """Tap test chung. Moi dong co them messages (MATCH_SYSTEM) va gold_label cho LLM."""
    splits = prepared_splits()
    test = list(splits["test"])
    random.Random(42).shuffle(test)  # --per-label / --limit lay mau dau: tranh lay theo thu tu dataset
    for r in test:
        r["gold_label"] = r["label"]
        r["messages"] = [
            {"role": "system", "content": prompts.MATCH_SYSTEM},
            {"role": "user", "content": prompts.match_user(r["resume"][:MAX_CHARS], r["jd"][:MAX_CHARS])},
        ]
    return test


# ---------------- LLM ----------------
class QuotaExhausted(Exception):
    pass


def _chat_waiting_on_429(model: str, system: str, user: str, max_wait_s: float):
    """Rate limit (429) khong phai loi cua model: cho dung thoi gian provider bao roi thu lai,
    thay vi tinh mau do la sai (lam hong ca bang so sanh)."""
    waited = 0.0
    while True:
        try:
            return llm.chat(model, system, user, temperature=0)
        except Exception as e:
            msg = str(e)
            if "429" not in msg:
                raise
            m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
            wait = (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3]) + 2) if m else 60
            if waited + wait > max_wait_s:
                raise QuotaExhausted(msg[:200]) from e
            print(f"  [{model}] rate-limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
            waited += wait


def load_preds() -> dict[tuple[str, str], dict]:
    """(model, key) -> ban ghi moi nhat. Ban ghi cu khong co key (luu theo vi tri) bi bo qua."""
    done = {}
    if PREDS.exists():
        for line in PREDS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if "key" in r:
                    done[(r["model"], r["key"])] = r
    return done


def evaluate(model: str, rows: dict[int, dict], done: dict, sleep: float, max_wait: float) -> None:
    todo = [i for i, row in rows.items()
            if (model, row["key"]) not in done or done[(model, row["key"])].get("error")
            or done[(model, row["key"])]["gold"] != row["gold_label"]]  # nhan doi -> chay lai
    print(f"[{model}] {len(rows) - len(todo)}/{len(rows)} da xong, con {len(todo)} mau", flush=True)
    for n, i in enumerate(todo, 1):
        row = rows[i]
        system, user = row["messages"][0]["content"], row["messages"][1]["content"]
        rec = {"model": model, "key": row["key"], "i": i, "gold": row["gold_label"], "pred": None, "latency": None}
        try:
            with llm.track_usage() as u:
                raw, rec["latency"] = _chat_waiting_on_429(model, system, user, max_wait)
            rec["cost"] = u.cost
            rec["raw"] = raw[:2000]
            try:
                rec["pred"] = llm.extract_json(raw).get("label")
            except Exception:
                pass  # JSON hong: van la ket qua hop le cua model (cot khac/loi)
        except QuotaExhausted as e:
            print(f"[{model}] het quota, dung o mau #{i}. Chay lai lenh sau de tiep tuc. ({e})", flush=True)
            return
        except Exception as e:  # loi goi model (mang, server tat...): ghi lai, lan sau chay lai
            rec.update(error=True, raw=f"ERROR: {str(e)[:300]}")
            print(f"  [{model}] #{i} error: {str(e)[:100]}", flush=True)
        with PREDS.open("a", encoding="utf-8") as f:  # ghi ngay: dung giua chung khong mat ket qua
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        done[(model, row["key"])] = rec
        print(f"  [{model}] {n}/{len(todo)} (#{i}) gold={rec['gold']} pred={rec['pred']}", flush=True)
        time.sleep(sleep)


# ---------------- ML ----------------
def ml_predict() -> dict[str, dict] | None:
    """key -> {gold, pred, latency, cost} cho toan bo tap test; None neu chua co model/features."""
    if not (ML_MODEL / "lgbm.txt").exists() or not ML_FEATURES.exists():
        print("Chua co model ML (python ml/train.py) hoac features (python ml/build_features.py): bo qua ML.")
        return None
    import lightgbm as lgb
    import numpy as np

    meta = json.loads((ML_MODEL / "meta.json").read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(ML_MODEL / "lgbm.txt"))
    rows = list(csv.DictReader(ML_FEATURES.open(encoding="utf-8")))
    X = np.array([[float(r[n]) for n in meta["features"]] for r in rows])
    t0 = time.perf_counter()
    p_fit = booster.predict(X)  # P(Fit)
    latency = (time.perf_counter() - t0) / len(rows)  # buoc tinh features (embedding) khong tinh vao day
    return {r["key"]: {"gold": r["label"], "pred": "Fit" if p >= 0.5 else "No Fit", "latency": latency, "cost": 0.0}
            for r, p in zip(rows, p_fit)}


# ---------------- report ----------------
def to_bin(label: str | None) -> str | None:
    """Good Fit / Potential Fit -> Fit; No Fit -> No Fit; Fit giu nguyen; con lai (JSON hong) -> None."""
    return "Fit" if label in ("Good Fit", "Potential Fit", "Fit") else "No Fit" if label == "No Fit" else None


def metrics(preds: list[dict]) -> dict:
    """preds: {gold, pred} theo 3 nhan hoac 2 nhan; cham tren 2 nhan."""
    pairs = [(to_bin(p["gold"]), to_bin(p["pred"])) for p in preds]
    recalls, f1s = [], []
    for k in BIN:
        tp = sum(pr == k and g == k for g, pr in pairs)
        gold_k = sum(g == k for g, _ in pairs)
        pred_k = sum(pr == k for _, pr in pairs)
        rec = tp / gold_k if gold_k else 0.0
        prec = tp / pred_k if pred_k else 0.0
        recalls.append(rec)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    lat = [p["latency"] for p in preds if p.get("latency") is not None]
    costs = [p["cost"] for p in preds if p.get("cost") is not None]
    return {
        "n": len(preds),
        "valid": sum(pr is not None for _, pr in pairs) / len(pairs),
        "acc": sum(g == pr for g, pr in pairs) / len(pairs),
        "bal_acc": statistics.mean(recalls),
        "f1": statistics.mean(f1s),
        "latency": statistics.mean(lat) if lat else None,
        "cost": sum(costs) / len(costs) * 1000 if costs else None,
    }


HEADER = ["| Model | N | Balanced acc | Macro-F1 | Accuracy | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |",
          "|---|---|---|---|---|---|---|---|"]


def row_md(name: str, m: dict, json_col: bool = True) -> str:
    lat = f"{m['latency']:.2f}" if m["latency"] is not None else "-"
    cost = f"{m['cost']:.3f}" if m["cost"] is not None else "-"
    valid = f"{m['valid']:.0%}" if json_col else "-"
    return f"| {name} | {m['n']} | {m['bal_acc']:.1%} | {m['f1']:.3f} | {m['acc']:.1%} | {valid} | {lat} | {cost} |"


def baselines(golds: list[str]) -> list[str]:
    golds = [to_bin(g) for g in golds]
    major = max(set(golds), key=golds.count)
    rng = random.Random(0)
    out = []
    for name, preds in [(f"_baseline: luôn đoán \"{major}\"_", [major] * len(golds)),
                        ("_baseline: đoán ngẫu nhiên_", [rng.choice(BIN) for _ in golds])]:
        out.append(row_md(name, metrics([{"gold": g, "pred": p} for g, p in zip(golds, preds)]), json_col=False))
    return out


def confusion_table(model: str, preds: list[dict]) -> str:
    cols = BIN + [OTHER]
    cm = {g: {c: 0 for c in cols} for g in BIN}
    for p in preds:
        cm[to_bin(p["gold"])][to_bin(p["pred"]) or OTHER] += 1
    out = [f"**{model}** (hàng = nhãn đúng, cột = model đoán)", "",
           "| Đúng \\ Đoán | " + " | ".join(cols) + " | Recall |", "|---" * (len(cols) + 2) + "|"]
    for g in BIN:
        tot = sum(cm[g].values())
        recall = f"{cm[g][g] / tot:.0%}" if tot else "-"
        out.append(f"| {g} | " + " | ".join(str(cm[g][c]) for c in cols) + f" | {recall} |")
    return "\n".join(out)


def report(all_rows: list[dict], subset: dict[int, dict], llms: list[str], done: dict,
           ml: dict[str, dict] | None) -> str:
    golds = [r["gold_label"] for r in subset.values()]
    counts = ", ".join(f"{golds.count(k)} {k}" for k in LABELS)
    out = [f"Tập con của tập test chung ({len(all_rows)} mẫu, 97 CV; ml/HUONG_DAN.md): "
           f"{len(subset)} mẫu ({counts}).",
           "Chấm trên 2 nhãn: Fit (Good Fit + Potential Fit) và No Fit; LLM trả 3 nhãn được gộp theo cùng cách. "
           "Balanced acc = trung bình recall 2 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~50%.",
           "", *HEADER, *baselines(golds)]
    confusions = []
    if ml is not None:
        missing = [r["key"] for r in all_rows if r["key"] not in ml]
        if missing:
            raise SystemExit(f"{len(missing)} cap test khong co trong {ML_FEATURES}: chay lai python ml/build_features.py")
        preds = [ml[r["key"]] for r in subset.values()]
        out.append(row_md(ML_NAME, metrics(preds), json_col=False))
        confusions.append(confusion_table(ML_NAME, preds))
    for m in llms:
        preds = [done[(m, r["key"])] for r in subset.values()
                 if (m, r["key"]) in done and not done[(m, r["key"])].get("error")]
        if len(preds) < len(subset):
            out.append(f"| {m} | {len(preds)}/{len(subset)} (chưa xong) | - | - | - | - | - | - |")
            continue
        out.append(row_md(m, metrics(preds)))
        confusions.append(confusion_table(m, preds))
    if ml is not None:
        out += ["", f"ML trên toàn bộ tập test ({len(all_rows)} cặp):", "", *HEADER,
                row_md(ML_NAME, metrics([ml[r["key"]] for r in all_rows]), json_col=False),
                "", "Lưu ý ML: dữ liệu chia theo CV nên gần như mọi JD của tập test đều có trong tập train, model ML có thể "
                "nhớ nhãn của JD (LLM thì không), nên kết quả ML có thể cao hơn lúc chạy thật với JD mới. "
                "Độ trễ ML chỉ tính bước dự đoán, không tính bước tính embedding."]
    if confusions:
        out += ["", "## Ma trận nhầm lẫn", "", "\n\n".join(confusions)]
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[], help="cac LLM can cham (vd. groq-gpt-oss)")
    p.add_argument("--limit", type=int, default=300, help="tap con cho LLM: N mau dau")
    p.add_argument("--per-label", type=int, default=0,
                   help="tap con cho LLM: N mau moi nhan (tap can bang); bo qua --limit")
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--max-wait", type=float, default=900,
                   help="giay toi da cho 1 mau khi bi 429; qua muc -> dung model do (het quota ngay)")
    p.add_argument("--report-only", action="store_true", help="khong goi LLM, chi dung du doan da luu")
    p.add_argument("--fresh", action="store_true", help="xoa du doan LLM cu, chay lai tu dau")
    args = p.parse_args()

    all_rows = load_data()
    if args.per_label:
        subset, count = {}, {k: 0 for k in LABELS}
        for i, r in enumerate(all_rows):
            if count[r["gold_label"]] < args.per_label:
                subset[i] = r
                count[r["gold_label"]] += 1
    else:
        subset = dict(enumerate(all_rows[: args.limit]))

    if args.fresh:
        PREDS.unlink(missing_ok=True)
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    done = load_preds()
    if not args.report_only:
        for m in args.models:
            evaluate(m, subset, done, args.sleep, args.max_wait)

    out = report(all_rows, subset, args.models, done, ml_predict())
    print("\n" + out)
    (RESULTS / "summary.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
