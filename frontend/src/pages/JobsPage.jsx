import { useEffect, useState } from "react";
import { api } from "../api";

export function MemoryPanel() {
  const [items, setItems] = useState([]);
  const [key, setKey] = useState("");
  const [value, setValue] = useState("");
  const load = () => api.memory().then(setItems).catch(() => {});
  useEffect(() => {
    load();
  }, []);

  async function add() {
    await api.putMemory(key, value);
    setKey("");
    setValue("");
    load();
  }

  return (
    <details className="card">
      <summary>Bộ nhớ của agent ({items.length})</summary>
      <p className="muted">Sở thích/mục tiêu agent dùng cho mọi lần chạy. Agent cũng tự ghi thêm.</p>
      {items.map((m) => (
        <div key={m.id} className="row" style={{ alignItems: "center" }}>
          <b>{m.key}</b>: <span>{m.value}</span>
          <button
            className="link"
            onClick={() => api.deleteMemory(m.id).then(load)}
          >
            Xóa
          </button>
        </div>
      ))}
      <div className="row" style={{ marginTop: 8 }}>
        <input placeholder="key (vd. preferred_location)" value={key} onChange={(e) => setKey(e.target.value)} />
        <input placeholder="value" value={value} onChange={(e) => setValue(e.target.value)} />
        <button onClick={add} disabled={!key || !value}>
          Lưu
        </button>
      </div>
    </details>
  );
}

export default function JobsPage({ resume, model }) {
  const [request, setRequest] = useState("");
  const [res, setRes] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState({});

  async function run() {
    setLoading(true);
    setError("");
    try {
      setRes(await api.searchJobs(resume, request, model));
    } catch (e) {
      setError(e.message);
    }
    setLoading(false);
  }

  async function save(j) {
    await api.createApp({
      company: j.company || "?",
      role: j.title,
      url: j.url,
      score: j.fit,
      jd: j.description,
      source: j.source,
    });
    setSaved((s) => ({ ...s, [j.id]: true }));
  }

  if (!resume) return <p>Hãy nhập CV ở tab 1 trước.</p>;

  return (
    <section>
      <h2>Agent tìm việc</h2>
      <p className="muted">
        Agent tự chọn từ khóa, gọi API Remotive / RemoteOK / Arbeitnow / RSS We Work Remotely, chấm độ
        phù hợp bằng embedding rồi chọn shortlist.
      </p>
      <textarea
        rows={2}
        placeholder="Yêu cầu thêm (tuỳ chọn), vd: backend Python, remote, không cần senior"
        value={request}
        onChange={(e) => setRequest(e.target.value)}
      />
      <button onClick={run} disabled={loading}>
        {loading ? "Agent đang tìm..." : "Chạy agent"}
      </button>
      {error && <p className="error">{error}</p>}
      <MemoryPanel />

      {res && (
        <>
          <div className="card">
            <p className="muted">
              {res.model} · {res.steps} bước · đã xem {res.searched} tin
            </p>
            <p>{res.final}</p>
            <details>
              <summary>Các bước agent ({res.trace.length} tool call)</summary>
              {res.trace.map((t, i) => (
                <div key={i} className="trace">
                  #{t.step} {t.tool}({JSON.stringify(t.args)}) → {t.result_preview.slice(0, 160)}
                </div>
              ))}
            </details>
          </div>
          {res.jobs.map((j) => (
            <div key={j.id} className="card">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <div>
                  <b>{j.title}</b> — {j.company} <span className="muted">· {j.location} · {j.source}</span>
                </div>
                {j.fit != null && <span className="badge">Fit {j.fit}</span>}
              </div>
              {j.reason && <p>{j.reason}</p>}
              <div className="tags">
                {j.tags.map((t) => (
                  <span key={t} className="tag">
                    {t}
                  </span>
                ))}
              </div>
              <div className="row" style={{ marginTop: 8 }}>
                <a href={j.url} target="_blank" rel="noreferrer">
                  Xem tin
                </a>
                <button onClick={() => save(j)} disabled={saved[j.id]}>
                  {saved[j.id] ? "Đã lưu ✓" : "Lưu vào Kanban"}
                </button>
              </div>
            </div>
          ))}
        </>
      )}
    </section>
  );
}
