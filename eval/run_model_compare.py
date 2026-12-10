"""So sanh cac model tren data/test.jsonl cho tac vu MATCH.

    python eval/run_model_compare.py --models jobpilot-ft groq-gpt-oss --limit 50
    python eval/run_model_compare.py --models jobpilot-ft groq-gpt-oss --limit 50 --report-only
    python eval/run_model_compare.py --models jobpilot-ft groq-gpt-oss --per-label 20   # tap can bang

--per-label N: lay N mau dau tien cua moi nhan (giu thu tu file) -> tap can bang, baseline da so ~33%.
Mau duoc danh so theo vi tri trong test.jsonl nen du doan cu dung lai duoc giua --limit va --per-label.

Chay duoc qua nhieu ngay: du doan tung mau ghi ngay vao eval/results/model_compare/predictions.jsonl;
lan chay sau bo qua mau da xong (loi goi model thi chay lai). Het quota (429 cho qua --max-wait)
-> dung model do, chay lai lenh hom sau de tiep tuc. --fresh: xoa ket qua cu, chay tu dau.

jobpilot-ft can server OpenAI-compatible dang chay, dat FT_BASE_URL:
  llama-server: http://localhost:8080/v1 (mac dinh) | Ollama: http://localhost:11434/v1
  (model trong Ollama phai ten jobpilot-ft, xem serving/README.md)

Metric: ti le JSON hop le, accuracy label (kem baseline luon doan nhan pho bien nhat),
do tre trung binh, ma tran nham lan + recall tung nhan -> eval/results/model_compare/summary.md (dua vao README).
"""
import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from app import llm  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")  # terminal Windows (cp1252) khong in duoc tieng Viet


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


LABELS = ["Good Fit", "Potential Fit", "No Fit"]
OTHER = "(khac/loi)"  # JSON hong, label la
RESULTS = ROOT / "eval" / "results" / "model_compare"
PREDS = RESULTS / "predictions.jsonl"


def load_preds() -> dict[tuple[str, int], dict]:
    """(model, i) -> ban ghi moi nhat."""
    done = {}
    if PREDS.exists():
        for line in PREDS.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["model"], r["i"])] = r
    return done


def evaluate(model: str, rows: dict[int, dict], done: dict, sleep: float, max_wait: float) -> None:
    todo = [i for i, row in rows.items()
            if (model, i) not in done or done[(model, i)].get("error")
            or done[(model, i)]["gold"] != row["gold_label"]]  # test.jsonl doi -> chay lai
    print(f"[{model}] {len(rows) - len(todo)}/{len(rows)} da xong, con {len(todo)} mau", flush=True)
    for n, i in enumerate(todo, 1):
        row = rows[i]
        system, user = row["messages"][0]["content"], row["messages"][1]["content"]
        rec = {"model": model, "i": i, "gold": row["gold_label"], "pred": None, "latency": None}
        try:
            raw, rec["latency"] = _chat_waiting_on_429(model, system, user, max_wait)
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
        done[(model, i)] = rec
        print(f"  [{model}] {n}/{len(todo)} (#{i}) gold={rec['gold']} pred={rec['pred']}", flush=True)
        time.sleep(sleep)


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


def report(models: list[str], rows: dict[int, dict], done: dict) -> str:
    golds = [r["gold_label"] for r in rows.values()]
    major = max(set(golds), key=golds.count)
    lines = [
        "| Model | N | JSON hợp lệ | Accuracy label | Độ trễ TB (s) |",
        "|---|---|---|---|---|",
        f"| _baseline: luôn đoán \"{major}\"_ | {len(rows)} | - | {golds.count(major) / len(rows):.1%} | - |",
    ]
    confusions = []
    for m in models:
        preds = [done[(m, i)] for i in rows if (m, i) in done and not done[(m, i)].get("error")]
        if len(preds) < len(rows):
            lines.append(f"| {m} | {len(preds)}/{len(rows)} (chưa xong) | - | - | - |")
            continue
        lat = [p["latency"] for p in preds if p["latency"] is not None]
        valid = sum(p["pred"] is not None for p in preds) / len(preds)
        acc = sum(p["pred"] == p["gold"] for p in preds) / len(preds)
        lines.append(f"| {m} | {len(preds)} | {valid:.1%} | {acc:.1%} | {statistics.mean(lat):.2f} |")
        confusions.append(confusion_table(m, preds))
    out = "\n".join(lines)
    if confusions:
        out += "\n\n## Ma trận nhầm lẫn\n\n" + "\n\n".join(confusions)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--per-label", type=int, default=0,
                   help="lay N mau moi nhan (tap can bang); bo qua --limit")
    p.add_argument("--sleep", type=float, default=0.0)
    p.add_argument("--max-wait", type=float, default=900,
                   help="giay toi da cho 1 mau khi bi 429; qua muc -> dung model do (het quota ngay)")
    p.add_argument("--report-only", action="store_true", help="khong goi model, chi dung bao cao tu file")
    p.add_argument("--fresh", action="store_true", help="xoa ket qua cu, chay lai tu dau")
    args = p.parse_args()

    with (ROOT / "data" / "test.jsonl").open(encoding="utf-8") as f:
        all_rows = [json.loads(line) for line in f]
    if args.per_label:
        rows, count = {}, {l: 0 for l in LABELS}
        for i, r in enumerate(all_rows):
            if count[r["gold_label"]] < args.per_label:
                rows[i] = r
                count[r["gold_label"]] += 1
    else:
        rows = dict(enumerate(all_rows[: args.limit]))
    if args.fresh:
        PREDS.unlink(missing_ok=True)
    PREDS.parent.mkdir(parents=True, exist_ok=True)
    done = load_preds()
    if not args.report_only:
        for m in args.models:
            evaluate(m, rows, done, args.sleep, args.max_wait)

    out = report(args.models, rows, done)
    print("\n" + out)
    if "## Ma trận nhầm lẫn" in out:  # chua model nao xong -> giu nguyen bang cu
        (RESULTS / "summary.md").write_text(out + "\n", encoding="utf-8")
    else:
        print("(chua model nao xong du mau -> khong ghi de eval/results/model_compare/summary.md)")


if __name__ == "__main__":
    main()
