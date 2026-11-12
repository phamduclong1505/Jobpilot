import { useEffect, useState } from "react";
import { api } from "../api";

function MemoryPanel() {
  const [items, setItems] = useState([]);
  const [text, setText] = useState("");
  const load = () => api.memory().then(setItems).catch(() => {});
  useEffect(() => {
    load();
  }, []);
  return (
    <details className="card">
      <summary>Bộ nhớ dài hạn ({items.length}) — agent truy hồi theo ngữ nghĩa, tự ghi preference & episode</summary>
      {items.map((m) => (
        <div key={m.id} className="row" style={{ alignItems: "center" }}>
          <span className="badge">{m.kind}</span> <span>{m.text}</span>
          <button className="link" onClick={() => api.deleteMemory(m.id).then(load)}>
            Xóa
          </button>
        </div>
      ))}
      <div className="row" style={{ marginTop: 8 }}>
        <input style={{ flex: 1 }} placeholder="vd. Tôi chỉ nhận việc remote" value={text} onChange={(e) => setText(e.target.value)} />
        <button onClick={() => api.addMemory(text, "preference").then(() => (setText(""), load()))} disabled={text.length < 3}>
          Lưu
        </button>
      </div>
    </details>
  );
}

function Trace({ trace }) {
  return (
    <div className="timeline">
      {trace.map((e, i) => (
        <div key={i} className={`ev ${e.kind} ${e.ok === false ? "fail" : ""}`}>
          <span className="t">{e.t}s</span> <b>{e.kind}</b>{" "}
          {e.kind === "llm" && (
            <>
              {e.tokens} tok · ${e.cost} · {e.latency}s {e.tool_calls.length > 0 && `→ ${e.tool_calls.join(", ")}`}
              {e.content && <div className="muted">{e.content}</div>}
            </>
          )}
          {e.kind === "tool" && (
            <>
              {e.name}({JSON.stringify(e.args)}) · {e.ms}ms
              <div className="muted">{e.result}</div>
            </>
          )}
          {(e.kind === "plan" || e.kind === "replan") && (
            <ol>
              {e.steps.map((s, j) => (
                <li key={j}>{s.goal}</li>
              ))}
            </ol>
          )}
          {e.kind === "step_start" && `#${e.index}: ${e.goal}`}
          {e.kind === "step_end" && `#${e.index} ${e.failed ? "FAILED" : "ok"}: ${e.result}`}
          {e.kind === "stop" && `budget: ${e.reason}`}
          {e.kind === "memory" && <pre>{e.recalled}</pre>}
        </div>
      ))}
    </div>
  );
}

export default function AgentPage({ resume, model }) {
  const [request, setRequest] = useState("");
  const [mode, setMode] = useState("react");
  const [maxSteps, setMaxSteps] = useState(12);
  const [maxCost, setMaxCost] = useState(0.05);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    try {
      setRes(await api.runAgent({ resume, request, mode, model, max_steps: maxSteps, max_cost_usd: maxCost }));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  if (!resume) return <p>Hãy nhập CV ở tab 1 trước.</p>;
  return (
    <section>
      <MemoryPanel />
      <h2>Career agent (tự viết, không framework)</h2>
      <textarea
        rows={3}
        placeholder="vd. Tìm 3 job remote về LLM/RAG, chấm match job tốt nhất và viết cover letter"
        value={request}
        onChange={(e) => setRequest(e.target.value)}
      />
      <div className="row cfg">
        <label>
          Mode{" "}
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="react">ReAct</option>
            <option value="plan">Plan-and-Execute</option>
          </select>
        </label>
        <label>
          max steps <input type="number" min={1} max={30} value={maxSteps} onChange={(e) => setMaxSteps(+e.target.value)} />
        </label>
        <label>
          max $ <input type="number" step={0.01} min={0.01} max={1} value={maxCost} onChange={(e) => setMaxCost(+e.target.value)} />
        </label>
        <button onClick={run} disabled={busy}>
          {busy ? "Agent đang chạy..." : "Chạy agent"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {res && (
        <>
          <div className="card">
            <p className="muted">
              {res.mode} · {res.steps} bước · dừng: {res.stopped} · {res.usage.llm_calls} LLM calls · {res.usage.tokens}{" "}
              tokens · ${res.usage.cost_usd} · {res.usage.wall_s}s · xem {res.seen_jobs} job
            </p>
            <pre className="letter">{res.final}</pre>
          </div>
          {res.shortlist.length > 0 && (
            <div className="card">
              <h3>Shortlist</h3>
              {res.shortlist.map((s) => (
                <div key={s.job_id} className="card small">
                  <b>
                    {s.title} @ {s.company}
                  </b>{" "}
                  {s.match != null && <span className="tag">match {s.match}</span>}
                  <span className="muted">
                    {s.location} · {s.reason}
                  </span>
                </div>
              ))}
            </div>
          )}
          {Object.entries(res.letters).map(([jid, l]) => (
            <details key={jid} className="card">
              <summary>Cover letter cho {jid} ({l.rounds.length} vòng review)</summary>
              <pre className="letter">{l.final}</pre>
            </details>
          ))}
          <details className="card" open>
            <summary>Trace ({res.trace.length} sự kiện)</summary>
            <Trace trace={res.trace} />
          </details>
        </>
      )}
    </section>
  );
}
