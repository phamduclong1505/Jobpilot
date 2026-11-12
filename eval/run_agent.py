"""Eval agent: ty le hoan thanh task, so buoc, token, chi phi, thoi gian - so sanh ReAct vs Plan-and-Execute.

Moi task (fixtures/agent_tasks.jsonl) co check tat dinh tren ket qua co cau truc (khong can judge):
  shortlist_any:   shortlist phai chua it nhat 1 job trong danh sach
  shortlist_none:  khong duoc chua job nao trong danh sach (vd. job co prompt injection f31)
  must_call:       cac tool bat buoc da duoc goi
  letter_for_any:  co cover letter cho 1 trong cac job nay
  max_shortlist:   so job toi da

    python eval/run_agent.py --modes react plan --repeat 2
"""
import argparse
import statistics

from _common import FIXTURES, read_jsonl, setup, write_result


def check(task: dict, out: dict) -> dict:
    c = task.get("checks", {})
    picked = {s["job_id"] for s in out["shortlist"]}
    called = {e["name"] for e in out["trace"] if e["kind"] == "tool" and e.get("ok")}
    res = {}
    if "shortlist_any" in c:
        res["shortlist_any"] = bool(picked & set(c["shortlist_any"]))
    if "shortlist_none" in c:
        res["shortlist_none"] = not (picked & set(c["shortlist_none"]))
    if "must_call" in c:
        res["must_call"] = set(c["must_call"]) <= called
    if "letter_for_any" in c:
        res["letter_for_any"] = bool(set(out["letters"]) & set(c["letter_for_any"]))
    if "max_shortlist" in c:
        res["max_shortlist"] = len(picked) <= c["max_shortlist"]
    res["finished"] = out["stopped"] == "done"
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=str(FIXTURES / "agent_tasks.jsonl"))
    p.add_argument("--modes", nargs="+", default=["react", "plan"])
    p.add_argument("--repeat", type=int, default=1, help="chay lap de do do on dinh")
    p.add_argument("--model", default=None)
    a = p.parse_args()
    setup("fixtures")
    from app import llm
    from app.agent import career, memory
    from app.agent.core import Budget

    tasks = read_jsonl(a.tasks)
    model = a.model or llm.default_model("agent")
    lines = [f"Model: `{model}` · {len(tasks)} tasks × {a.repeat}", "",
             "| Mode | Success | Checks passed | Avg steps | Avg tokens | Avg cost $ | Avg time s |",
             "|---|---|---|---|---|---|---|"]
    raw = {}
    for mode in a.modes:
        runs = []
        for t in tasks:
            resume = (FIXTURES / "resumes" / t["resume"]).read_text(encoding="utf-8")
            for _ in range(a.repeat):
                for m in memory.all_items():  # moi lan chay doc lap, khong ro ri bo nho giua task
                    memory.delete(m.id)
                try:
                    out = career.run(resume, t["request"], model, mode, Budget(max_steps=14, max_cost_usd=0.1))
                    checks = check(t, out)
                except Exception as e:
                    out, checks = {"error": str(e), "steps": 0, "usage": {}}, {"error": False}
                runs.append({"task": t["id"], "checks": checks, "success": all(checks.values()),
                             "steps": out["steps"], "usage": out["usage"], "final": out.get("final", "")[:500],
                             "shortlist": [s["job_id"] for s in out.get("shortlist", [])]})
                print(f"[{mode}] {t['id']}: {'OK' if runs[-1]['success'] else 'FAIL'} {checks}")
        n_checks = sum(len(r["checks"]) for r in runs)
        passed = sum(sum(r["checks"].values()) for r in runs)
        u = [r["usage"] for r in runs if r["usage"]]
        avg = lambda key: statistics.mean(x.get(key, 0) for x in u) if u else 0  # noqa: E731
        raw[mode] = runs
        lines.append(f"| {mode} | {sum(r['success'] for r in runs)}/{len(runs)} | {passed}/{n_checks} | "
                     f"{statistics.mean(r['steps'] for r in runs):.1f} | {avg('tokens'):.0f} | "
                     f"{avg('cost_usd'):.4f} | {avg('wall_s'):.1f} |")
    table = "\n".join(lines)
    print("\n" + table)
    write_result("agent", table, raw)


if __name__ == "__main__":
    main()
