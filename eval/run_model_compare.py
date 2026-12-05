"""So sanh cac model tren data/test.jsonl cho tac vu MATCH.

    python eval/run_model_compare.py --models jobpilot-ft groq-llama --limit 100

jobpilot-ft can llama-server dang chay (FT_BASE_URL, mac dinh http://localhost:8080/v1), xem serving/README.md.

Metric: ti le JSON hop le, accuracy cua label, do tre trung binh.
Ket qua in ra man hinh va ghi vao eval/results.md (dua bang nay vao README).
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


def _chat_waiting_on_429(model: str, system: str, user: str, max_wait_s: float = 3600):
    """Rate limit (429) khong phai loi cua model: cho dung thoi gian provider bao roi thu lai,
    thay vi tinh mau do la sai (lam hong ca bang so sanh)."""
    waited = 0.0
    while True:
        try:
            return llm.chat(model, system, user, temperature=0)
        except Exception as e:
            msg = str(e)
            if "429" not in msg or waited >= max_wait_s:
                raise
            m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
            wait = (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3]) + 2) if m else 60
            print(f"  [{model}] rate-limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
            waited += wait


def evaluate(model: str, rows: list[dict], sleep: float) -> dict:
    valid = correct = 0
    latencies = []
    for i, row in enumerate(rows):
        system, user = row["messages"][0]["content"], row["messages"][1]["content"]
        try:
            text, latency = _chat_waiting_on_429(model, system, user)
            latencies.append(latency)
            pred = llm.extract_json(text)
            valid += 1
            correct += pred.get("label") == row["gold_label"]
        except Exception as e:
            print(f"  [{model}] #{i} error: {str(e)[:100]}", flush=True)
        print(f"  [{model}] {i + 1}/{len(rows)} correct={correct}", flush=True)
        time.sleep(sleep)
    n = len(rows)
    return {
        "model": model,
        "n": n,
        "json_valid": valid / n,
        "accuracy": correct / n,
        "latency": statistics.mean(latencies) if latencies else 0,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--sleep", type=float, default=0.0)
    args = p.parse_args()

    with (ROOT / "data" / "test.jsonl").open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f][: args.limit]

    lines = [
        "| Model | N | JSON hợp lệ | Accuracy label | Độ trễ TB (s) |",
        "|---|---|---|---|---|",
    ]
    for m in args.models:
        print(f"Evaluating {m} on {len(rows)} samples...")
        r = evaluate(m, rows, args.sleep)
        lines.append(
            f"| {r['model']} | {r['n']} | {r['json_valid']:.1%} | {r['accuracy']:.1%} | {r['latency']:.2f} |"
        )
    table = "\n".join(lines)
    print("\n" + table)
    (ROOT / "eval" / "results.md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
