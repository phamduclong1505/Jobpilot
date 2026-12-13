"""Buoc 3 classifier Match: LLM trich xuat co cau truc cho moi CV va JD (training/HUONG_DAN_ML.md muc 3.2).

    python data/extract_docs.py --model gemini-flash --limit 20     # chay thu 20 CV + 20 JD, doc lai
    python data/extract_docs.py --model gemini-flash                # chay het (~643 CV + 351 JD)

- Doc tai lieu tu data/ml/{train,val,test}.jsonl (da lam sach). Logic + prompt: backend/app/extract.py.
- Cache theo hash van ban: data/extracted/{cv,jd}.jsonl (khong vao git). Chay lai tu bo qua cai da co.
- 429 -> cho roi thu lai; cho qua --max-wait -> het quota: dung, chay lai lenh de tiep tuc.
- --limit: lay N tai lieu dau theo thu tu ngau nhien co dinh (seed 42) -> mau chay thu on dinh.
- --review: in ket qua da cache cua mau chay thu (khong goi API) de doi chieu voi van ban goc.
Khong train gi o day.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
load_dotenv(ROOT / "backend" / ".env")

from app import extract  # noqa: E402

ML = ROOT / "data" / "ml"
OUT = ROOT / "data" / "extracted"


class QuotaExhausted(Exception):
    pass


def docs() -> dict[str, list[str]]:
    cv, jd = set(), set()
    for s in ("train", "val", "test"):
        path = ML / f"{s}.jsonl"
        if not path.exists():
            sys.exit(f"Thieu {path.relative_to(ROOT)}: chay python data/prepare_ml_data.py truoc.")
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            cv.add(r["resume"])
            jd.add(r["jd"])
    out = {}
    for kind, items in (("cv", cv), ("jd", jd)):
        items = sorted(items)
        random.Random(42).shuffle(items)
        out[kind] = items
    return out


def load_cache(kind: str) -> dict[str, dict]:
    path = OUT / f"{kind}.jsonl"
    if not path.exists():
        return {}
    return {r["hash"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r}


def call(fn, text: str, model: str, max_wait: float):
    waited = 0.0
    while True:
        try:
            return fn(text, model)
        except Exception as e:
            msg = str(e)
            if "429" not in msg:
                raise
            m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
            wait = (int(m[1] or 0) * 3600 + int(m[2] or 0) * 60 + float(m[3]) + 2) if m else 60
            if "exceeded your current quota" in msg or waited + wait > max_wait:
                raise QuotaExhausted(msg[:200]) from e
            print(f"  rate-limited, waiting {wait:.0f}s", flush=True)
            time.sleep(wait)
            waited += wait


def run(kind: str, texts: list[str], args) -> bool:
    fn = extract.extract_cv if kind == "cv" else extract.extract_jd
    cache = load_cache(kind)
    todo = [t for t in texts if extract.text_hash(t) not in cache]
    print(f"{kind}: {len(texts) - len(todo)}/{len(texts)} có sẵn, cần gọi {len(todo)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fails = 0
    with (OUT / f"{kind}.jsonl").open("a", encoding="utf-8") as f:
        for i, t in enumerate(todo, 1):
            try:
                info = call(fn, t, args.model, args.max_wait)
            except QuotaExhausted as e:
                print(f"Hết quota ({e}). Chạy lại lệnh để tiếp tục.")
                return False
            except Exception as e:
                fails += 1
                print(f"  lỗi, bỏ qua {extract.text_hash(t)}: {str(e)[:150]}")
                time.sleep(args.sleep)
                continue
            rec = {"hash": extract.text_hash(t), "model": args.model, "info": info.model_dump()}
            if kind == "cv":
                rec["years_exp"] = extract.years_exp(info, t)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{kind}: {i}/{len(todo)}", flush=True)
            time.sleep(args.sleep)
    print(f"{kind}: xong, {fails} lỗi")
    return True


def review(kind: str, texts: list[str]) -> None:
    cache = load_cache(kind)
    for t in texts:
        r = cache.get(extract.text_hash(t))
        if not r:
            continue
        print("=" * 100)
        print(t[:1500].replace("\n", " "), "..." if len(t) > 1500 else "")
        print("-" * 40)
        print(json.dumps({k: v for k, v in r.items() if k != "hash"}, ensure_ascii=False, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gemini-flash", help="model trong backend/app/llm.py")
    p.add_argument("--kind", choices=["cv", "jd", "both"], default="both")
    p.add_argument("--limit", type=int, default=0, help="chi lay N tai lieu moi loai (chay thu)")
    p.add_argument("--sleep", type=float, default=7.0)
    p.add_argument("--max-wait", type=float, default=900)
    p.add_argument("--review", action="store_true")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    all_docs = docs()
    kinds = ["cv", "jd"] if args.kind == "both" else [args.kind]
    for kind in kinds:
        texts = all_docs[kind][:args.limit] if args.limit else all_docs[kind]
        if args.review:
            review(kind, texts)
        elif not run(kind, texts, args):
            return


if __name__ == "__main__":
    main()
