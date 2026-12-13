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

function ToolsPanel() {
  const [tools, setTools] = useState([]);
  useEffect(() => {
    api.agentTools().then(setTools).catch(() => {});
  }, []);
  return (
    <details className="card">
      <summary>Tool của agent ({tools.length})</summary>
      {tools.map((t) => (
        <div key={t.name} className="card small">
          <b>
            <code>{t.name}</code>
          </b>{" "}
          {t.max_calls != null && <span className="tag">≤ {t.max_calls} lần/lượt</span>}
          <div className="muted">{t.description}</div>
          {t.args.length > 0 && (
            <div className="muted">
              Tham số:{" "}
              {t.args.map((a, i) => (
                <span key={a.name} title={a.description}>
                  {i > 0 && ", "}
                  <code>
                    {a.name}
                    {a.required ? "" : "?"}: {a.type}
                  </code>
                </span>
              ))}
            </div>
          )}
        </div>
      ))}
    </details>
  );
}

const STOP_LABEL = {
  done: "Hoàn thành",
  max_steps: "Hết số bước",
  max_tokens: "Hết token",
  max_cost: "Hết ngân sách $",
  timeout: "Hết thời gian",
};

function fmtArgs(args) {
  if (!args || typeof args !== "object") return String(args ?? "");
  return Object.entries(args)
    .filter(([, v]) => v != null && v !== "")
    .map(([k, v]) => `${k}=${typeof v === "string" ? `"${v}"` : JSON.stringify(v)}`)
    .join(", ");
}

function Meter({ label, used, max, fmt = (v) => v }) {
  const pct = max ? Math.min(100, (used / max) * 100) : 0;
  const level = pct >= 100 ? "full" : pct >= 75 ? "warn" : "";
  return (
    <div className="meter">
      <div className="meter-head">
        <span>{label}</span>
        <span>
          <b>{fmt(used)}</b> / {fmt(max)}
        </span>
      </div>
      <div className="bar">
        <div className={`fill ${level}`} style={{ width: `${pct}%` }} />
      </div>
    </div>
  );
}

function ResourcePanel({ res }) {
  const b = res.budget;
  const u = res.usage;
  if (!b) return null; // lan chay cu chua co thong tin ngan sach
  return (
    <div className="card">
      <h3>Kiểm soát tài nguyên</h3>
      <p className="muted">
        Mọi lần gọi LLM, kể cả bên trong tool, đều tính vào ngân sách. Chạm một giới hạn bất kỳ thì agent dừng và tổng
        kết với những gì đã có.
      </p>
      <div className="meters">
        <Meter label="Bước (lượt LLM)" used={res.steps} max={b.max_steps} />
        <Meter label="Token" used={u.tokens} max={b.max_tokens} fmt={(v) => v.toLocaleString()} />
        <Meter label="Chi phí" used={u.cost_usd} max={b.max_cost_usd} fmt={(v) => `$${Number(v).toFixed(4)}`} />
        <Meter label="Thời gian" used={u.wall_s} max={b.timeout_s} fmt={(v) => `${Math.round(v)}s`} />
      </div>
      <table>
        <thead>
          <tr>
            <th>Tool</th>
            <th>Đã gọi / giới hạn</th>
            <th>Lỗi</th>
            <th>Bị chặn</th>
          </tr>
        </thead>
        <tbody>
          {res.tools.map((t) => (
            <tr key={t.name} className={t.calls || t.blocked ? "" : "dim"}>
              <td>
                <code>{t.name}</code>
              </td>
              <td>
                {t.calls} / {t.max_calls ?? "∞"}
              </td>
              <td className={t.failed ? "error" : ""}>{t.failed || "–"}</td>
              <td className={t.blocked ? "warn-text" : ""}>{t.blocked || "–"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="muted">
        {u.llm_calls} lần gọi LLM · thời gian chờ LLM {u.llm_latency_s}s · đã xem {res.seen_jobs} job
      </p>
    </div>
  );
}

function groupSteps(trace) {
  const groups = [];
  let cur = null;
  for (const e of trace) {
    if (e.kind === "llm") {
      cur = { llm: e, tools: [] };
      groups.push(cur);
    } else if (e.kind === "tool" && cur) {
      cur.tools.push(e);
    } else {
      groups.push({ note: e });
      cur = null;
    }
  }
  return groups;
}

function ToolEvent({ e }) {
  const status = e.blocked ? "blocked" : e.ok ? "ok" : "fail";
  const badge =
    e.blocked === "call_limit" ? "chặn: vượt giới hạn" : e.blocked === "repeat" ? "chặn: gọi lặp" : e.ok ? "ok" : "lỗi";
  return (
    <details className={`tool-ev ${status}`}>
      <summary>
        <code>{e.name}</code>
        <span className="args">({fmtArgs(e.args)})</span>
        <span className={`pill ${status}`}>{badge}</span>
        <span className="muted">
          {e.ms}ms{e.cost > 0 && ` · $${e.cost}`}
        </span>
      </summary>
      <pre>{e.result}</pre>
    </details>
  );
}

function Trace({ trace }) {
  let n = 0;
  return (
    <div className="steps">
      {groupSteps(trace).map((g, i) => {
        if (g.note) {
          const e = g.note;
          return (
            <div key={i} className={`step note ${e.kind}`}>
              {e.kind === "memory" ? (
                <details>
                  <summary>Truy hồi bộ nhớ dài hạn</summary>
                  <pre>{e.recalled || "(trống)"}</pre>
                </details>
              ) : e.kind === "stop" ? (
                <span>Dừng do ngân sách: {STOP_LABEL[e.reason] || e.reason}, chuyển sang tổng kết</span>
              ) : e.kind === "tool_rejected" ? (
                <span className="error">Provider từ chối tool call: {e.error}</span>
              ) : (
                <span>{e.kind}</span>
              )}
            </div>
          );
        }
        n += 1;
        const l = g.llm;
        return (
          <div key={i} className="step">
            <div className="step-head">
              <b>Bước {n}</b>
              <span className="muted">
                {l.t}s · {l.tokens} tok · ${l.cost} · {l.latency}s
              </span>
              {l.cum_tokens != null && (
                <span className="muted right">
                  tích lũy: {l.cum_tokens.toLocaleString()} tok · ${l.cum_cost}
                </span>
              )}
            </div>
            {l.content && <p className="thought">{l.content}</p>}
            {g.tools.map((e, j) => (
              <ToolEvent key={j} e={e} />
            ))}
          </div>
        );
      })}
    </div>
  );
}

export default function AgentPage({ resume }) {
  const [request, setRequest] = useState("");
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    try {
      setRes(await api.runAgent({ resume, request }));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  if (!resume) return <p>Hãy nhập CV ở tab 1 trước.</p>;
  return (
    <section>
      <MemoryPanel />
      <ToolsPanel />
      <h2>Career agent (tự viết, không framework)</h2>
      <textarea
        rows={3}
        placeholder="vd. Tìm 3 job remote về LLM/RAG, chấm match job tốt nhất"
        value={request}
        onChange={(e) => setRequest(e.target.value)}
      />
      <div className="row cfg">
        <button onClick={run} disabled={busy}>
          {busy ? "Agent đang chạy..." : "Chạy agent"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {res && (
        <>
          <div className="card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <h3 style={{ margin: 0 }}>Kết quả</h3>
              <span className={`pill ${res.stopped === "done" ? "ok" : "blocked"}`}>
                {STOP_LABEL[res.stopped] || res.stopped}
              </span>
            </div>
            <p className="answer">{res.final}</p>
          </div>

          {res.shortlist.length > 0 && (
            <div className="card">
              <h3>Shortlist ({res.shortlist.length})</h3>
              {res.shortlist.map((s) => (
                <div key={s.job_id} className="card small">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <b>
                      {s.url ? (
                        <a href={s.url} target="_blank" rel="noreferrer">
                          {s.title}
                        </a>
                      ) : (
                        s.title
                      )}{" "}
                      @ {s.company}
                    </b>
                    {s.match != null && <span className="tag">match {s.match}/100</span>}
                  </div>
                  <span className="muted">{s.location}</span>
                  <span>{s.reason}</span>
                </div>
              ))}
            </div>
          )}

          <ResourcePanel res={res} />

          <details className="card">
            <summary>
              Các bước agent đã làm ({res.steps} bước, {res.trace.filter((e) => e.kind === "tool").length} lần gọi
              tool)
            </summary>
            <Trace trace={res.trace} />
          </details>
        </>
      )}
    </section>
  );
}
