"""So sanh ai quyet dinh NHAN match tot hon: classifier ML vs cac LLM, tren cung tap test.

    python eval/run_model_compare.py                                                  # chi classifier
    python eval/run_model_compare.py --models groq-gpt-oss --per-label 20       # + LLM, tap can bang
    python eval/run_model_compare.py --models groq-gpt-oss --per-label 20 --report-only

Tap test: data/test.jsonl (300 mau, tao boi data/prepare_llm_data.py, chia theo CV).
Classifier "ml-classifier" (TF-IDF + logistic regression, training/train_classifier.py) duoc train LAI
ngay trong script tren data/ml/ (ca 8000 cap) tru moi cap co CV nam trong test -> khong CV nao trung
giua train va test, giong dieu kien cua LLM. (Model trong app thi train tren ca 8000 cap, khong dung o day.)
Classifier khong ton gi nen luon cham ca 300 mau, va cham them tren dung tap con cua LLM de so cung mau.

--per-label N: tap con N mau dau tien moi nhan (giu thu tu file) cho LLM; khong co -> --limit mau dau.
Du doan LLM luu theo key (hash cap CV+JD), khong theo vi tri: tao lai test.jsonl thi cap trung van dung lai,
cap moi moi phai chay; dung lai duoc giua --limit va --per-label.

LLM chay duoc qua nhieu ngay: moi du doan ghi ngay vao eval/results/model_compare/predictions.jsonl;
lan sau bo qua mau da xong (loi goi model thi chay lai). Het quota (429 cho qua --max-wait)
-> dung model do, chay lai lenh hom sau. --fresh: xoa du doan LLM cu.

jobpilot-ft (Qwen fine-tune) khong so o day: no duoc train de GIAI THICH nhan cho san (prompts.EXPLAIN_SYSTEM),
khong phai de tu phan loai.

Metric: balanced accuracy (trung binh recall 3 nhan; doan bua / luon doan 1 nhan ~33%), macro-F1,
accuracy, loi nang (Good Fit <-> No Fit), JSON hop le, do tre, chi phi; ma tran nham lan
-> eval/results/model_compare/summary.md.
"""
import argparse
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
sys.path.insert(0, str(ROOT / "training"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # terminal Windows (cp1252) khong in duoc tieng Viet

LABELS = ["Good Fit", "Potential Fit", "No Fit"]
OTHER = "(khac/loi)"  # JSON hong, label la
CLASSIFIER = "ml-classifier"
RESULTS = ROOT / "eval" / "results" / "model_compare"
PREDS = RESULTS / "predictions.jsonl"


# ---------------- classifier ----------------
def classifier_preds(test: list[dict]) -> dict[int, dict]:
    """Train classifier tren data/ml/ tru cac cap co CV trong test, du doan tung mau test."""
    from train_classifier import features, fit, pairs_of

    ml = []
    for name in ("train.jsonl", "test.jsonl"):
        path = ROOT / "data" / "ml" / name
        if not path.exists():
            sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python data/prepare_ml_data.py truoc.")
        ml += [json.loads(line) for line in path.open(encoding="utf-8")]
    by_key = {r["key"]: r for r in ml}
    missing = [r["key"] for r in test if r["key"] not in by_key]
    if missing:
        sys.exit(f"{len(missing)} mau test khong co trong data/ml/ (dataset doi?): chay lai prepare_ml_data.py")
    test_ml = [by_key[r["key"]] for r in test]  # van ban day du (LLM nhan ban cat 4000 ky tu)
    test_resumes = {r["resume"] for r in test_ml}
    train = [r for r in ml if r["resume"] not in test_resumes]
    print(f"[{CLASSIFIER}] train {len(train)} cap ({len(ml) - len(train)} cap bo vi trung CV voi test)", flush=True)
    tf, clf = fit(train)
    t0 = time.perf_counter()
    pred = clf.predict(features(tf, pairs_of(test_ml)))
    lat = (time.perf_counter() - t0) / len(test)  # chi thoi gian du doan, khong tinh train
    return {i: {"gold": r["gold_label"], "pred": LABELS[p], "latency": lat, "cost": 0.0}
            for i, (r, p) in enumerate(zip(test, pred))}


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


# ---------------- report ----------------
def metrics(preds: list[dict]) -> dict:
    recalls, f1s = [], []
    for k in LABELS:
        tp = sum(p["pred"] == k and p["gold"] == k for p in preds)
        gold_k = sum(p["gold"] == k for p in preds)
        pred_k = sum(p["pred"] == k for p in preds)
        rec = tp / gold_k if gold_k else 0.0
        prec = tp / pred_k if pred_k else 0.0
        recalls.append(rec)
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    lat = [p["latency"] for p in preds if p.get("latency") is not None]
    costs = [p["cost"] for p in preds if p.get("cost") is not None]
    return {
        "n": len(preds),
        "valid": sum(p["pred"] in LABELS for p in preds) / len(preds),
        "acc": sum(p["pred"] == p["gold"] for p in preds) / len(preds),
        "bal_acc": statistics.mean(recalls),
        "f1": statistics.mean(f1s),
        "severe": sum({p["pred"], p["gold"]} == {"Good Fit", "No Fit"} for p in preds) / len(preds),
        "latency": statistics.mean(lat) if lat else None,
        "cost": sum(costs) / len(costs) * 1000 if costs else None,
    }


HEADER = ["| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | "
          "Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |", "|---|---|---|---|---|---|---|---|---|"]


def row_md(name: str, m: dict, json_col: bool = True) -> str:
    lat = f"{m['latency']:.2f}" if m["latency"] is not None else "-"
    cost = f"{m['cost']:.3f}" if m["cost"] is not None else "-"
    return (f"| {name} | {m['n']} | {m['bal_acc']:.1%} | {m['f1']:.3f} | {m['acc']:.1%} | {m['severe']:.1%} | "
            f"{m['valid']:.0%} | {lat} | {cost} |" if json_col else
            f"| {name} | {m['n']} | {m['bal_acc']:.1%} | {m['f1']:.3f} | {m['acc']:.1%} | {m['severe']:.1%} | "
            f"- | {lat} | {cost} |")


def baselines(golds: list[str]) -> list[str]:
    major = max(set(golds), key=golds.count)
    rng = random.Random(0)
    out = []
    for name, preds in [(f"_baseline: luôn đoán \"{major}\"_", [major] * len(golds)),
                        ("_baseline: đoán ngẫu nhiên_", [rng.choice(LABELS) for _ in golds])]:
        out.append(row_md(name, metrics([{"gold": g, "pred": p} for g, p in zip(golds, preds)]), json_col=False))
    return out


def confusion_table(model: str, preds: list[dict]) -> str:
    cols = LABELS + [OTHER]
    cm = {g: {c: 0 for c in cols} for g in LABELS}
    for p in preds:
        cm[p["gold"]][p["pred"] if p["pred"] in LABELS else OTHER] += 1
    out = [f"**{model}** (hàng = nhãn đúng, cột = model đoán)", "",
           "| Đúng \\ Đoán | " + " | ".join(cols) + " | Recall |", "|---" * (len(cols) + 2) + "|"]
    for g in LABELS:
        tot = sum(cm[g].values())
        recall = f"{cm[g][g] / tot:.0%}" if tot else "-"
        out.append(f"| {g} | " + " | ".join(str(cm[g][c]) for c in cols) + f" | {recall} |")
    return "\n".join(out)


def report(all_rows: list[dict], subset: dict[int, dict], llms: list[str], clf: dict[int, dict],
           done: dict) -> str:
    n_train_note = ("Classifier train lại trong script trên data/ml/ trừ mọi cặp có CV nằm trong test "
                    "(không CV nào trùng giữa train và test, giống điều kiện của LLM).")
    out = [f"Tập test: data/test.jsonl ({len(all_rows)} mẫu, chia theo CV). {n_train_note}",
           "Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%. "
           "Lỗi nặng = nhầm giữa Good Fit và No Fit.", ""]
    confusions = []

    if llms:
        golds = [r["gold_label"] for r in subset.values()]
        counts = ", ".join(f"{golds.count(k)} {k}" for k in LABELS)
        out += [f"## Cùng tập con LLM ({len(subset)} mẫu: {counts})", "", *HEADER, *baselines(golds)]
        sub_clf = [clf[i] for i in subset]
        out.append(row_md(f"**{CLASSIFIER}**", metrics(sub_clf)))
        confusions.append(confusion_table(f"{CLASSIFIER} ({len(subset)} mẫu)", sub_clf))
        for m in llms:
            preds = [done[(m, r["key"])] for r in subset.values()
                     if (m, r["key"]) in done and not done[(m, r["key"])].get("error")]
            if len(preds) < len(subset):
                out.append(f"| {m} | {len(preds)}/{len(subset)} (chưa xong) | - | - | - | - | - | - | - |")
                continue
            out.append(row_md(m, metrics(preds)))
            confusions.append(confusion_table(m, preds))
        out.append("")

    golds = [r["gold_label"] for r in all_rows]
    counts = ", ".join(f"{golds.count(k)} {k}" for k in LABELS)
    full = list(clf.values())
    out += [f"## Classifier trên toàn bộ test ({len(all_rows)} mẫu: {counts})", "", *HEADER, *baselines(golds),
            row_md(f"**{CLASSIFIER}**", metrics(full))]
    confusions.append(confusion_table(f"{CLASSIFIER} ({len(all_rows)} mẫu)", full))
    return "\n".join(out) + "\n\n## Ma trận nhầm lẫn\n\n" + "\n\n".join(confusions)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[], help="cac LLM so voi classifier (vd. groq-gpt-oss)")
    p.add_argument("--limit", type=int, default=300, help="tap con cho LLM: N mau dau")
    p.add_argument("--per-label", type=int, default=0,
                   help="tap con cho LLM: N mau moi nhan (tap can bang); bo qua --limit")
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--max-wait", type=float, default=900,
                   help="giay toi da cho 1 mau khi bi 429; qua muc -> dung model do (het quota ngay)")
    p.add_argument("--report-only", action="store_true", help="khong goi LLM, chi dung du doan da luu")
    p.add_argument("--fresh", action="store_true", help="xoa du doan LLM cu, chay lai tu dau")
    args = p.parse_args()

    with (ROOT / "data" / "test.jsonl").open(encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f]
    if args.per_label:
        subset, count = {}, {k: 0 for k in LABELS}
        for i, r in enumerate(all_rows):
            if count[r["gold_label"]] < args.per_label:
                subset[i] = r
                count[r["gold_label"]] += 1
    else:
        subset = dict(enumerate(all_rows[: args.limit]))

    clf = classifier_preds(all_rows)

    if args.fresh:
        PREDS.unlink(missing_ok=True)
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    done = load_preds()
    if not args.report_only:
        for m in args.models:
            evaluate(m, subset, done, args.sleep, args.max_wait)

    out = report(all_rows, subset, args.models, clf, done)
    print("\n" + out)
    (RESULTS / "summary.md").write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
