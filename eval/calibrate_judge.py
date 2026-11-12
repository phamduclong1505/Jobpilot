"""Hieu chinh judge voi nhan nguoi: judge co dang tin khong?

File nhan: moi dong {question, context, answer, human_faithful: 0|1}. Mau co san:
eval/fixtures/judge_labels.jsonl (8 dong) - nen bo sung toi ~50 dong tu output that cua he thong.

    python eval/calibrate_judge.py --labels eval/fixtures/judge_labels.jsonl --models gemini-flash groq-llama
Metric: accuracy, Cohen's kappa, recall khi bat cau tra loi KHONG trung thuc (quan trong nhat).
"""
import argparse

from _common import FIXTURES, read_jsonl, setup, write_result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default=str(FIXTURES / "judge_labels.jsonl"))
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--threshold", type=float, default=1.0, help="faithful neu faithfulness >= nguong")
    a = p.parse_args()
    setup("fixtures")
    from app import llm
    import metrics as M
    from judge import judge

    rows = read_jsonl(a.labels)
    human = [int(r["human_faithful"]) for r in rows]
    lines = ["| Judge model | N | Accuracy | Cohen κ | Recall (unfaithful) | Precision (unfaithful) |",
             "|---|---|---|---|---|---|"]
    raw = {}
    for m in a.models or [llm.default_model("judge")]:
        pred = []
        for r in rows:
            j = judge(r["question"], r["context"], r["answer"], m)
            pred.append(int(j["faithfulness"] >= a.threshold))
        tp = sum(h == 0 and p_ == 0 for h, p_ in zip(human, pred))
        rec = tp / max(1, human.count(0))
        prec = tp / max(1, pred.count(0))
        acc = sum(h == p_ for h, p_ in zip(human, pred)) / len(rows)
        kappa = M.cohen_kappa(human, pred)
        raw[m] = {"pred": pred, "accuracy": acc, "kappa": kappa}
        lines.append(f"| {m} | {len(rows)} | {acc:.2f} | {kappa:.2f} | {rec:.2f} | {prec:.2f} |")
    table = "\n".join(lines)
    print(table)
    write_result("judge_calibration", table, raw)


if __name__ == "__main__":
    main()
