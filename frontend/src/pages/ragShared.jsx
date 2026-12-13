import { useEffect, useState } from "react";
import { api } from "../api";

export const DEFAULT_CFG = { k: 10 };

export function Usage({ u }) {
  if (!u) return null;
  return (
    <span className="muted">
      {u.llm_calls} LLM calls · {u.tokens} tokens · ${u.cost_usd}
    </span>
  );
}

export function IndexPanel() {
  const [stats, setStats] = useState(null);
  const [queries, setQueries] = useState("python backend, machine learning, frontend react, devops");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const refresh = () => api.stats().then(setStats).catch((e) => setMsg(e.message));
  useEffect(() => {
    refresh();
  }, []);

  async function crawl() {
    setBusy(true);
    setMsg("");
    try {
      const qs = queries.split(",").map((s) => s.trim()).filter(Boolean);
      const r = await api.ingest(qs, 30);
      setMsg(`+${r.added} mới, ${r.updated} cập nhật, ${r.fetched} đã tải. Lỗi: ${Object.keys(r.errors).length}`);
      setStats(r.index);
    } catch (e) {
      setMsg(e.message);
    }
    setBusy(false);
  }

  return (
    <details className="card">
      <summary>
        Index: {stats ? `${stats.jobs} jobs · ${stats.chunks} chunks · ${stats.embedding_backend} · ${stats.vector_store}` : "…"}
      </summary>
      <p className="muted">Crawl tin tuyển dụng từ Remotive / RemoteOK / Arbeitnow rồi chunk + embed.</p>
      <div className="row">
        <input style={{ flex: 1 }} value={queries} onChange={(e) => setQueries(e.target.value)} />
        <button onClick={crawl} disabled={busy}>
          {busy ? "Đang crawl..." : "Crawl & index"}
        </button>
      </div>
      {msg && <p className="muted">{msg}</p>}
    </details>
  );
}

export function Config({ cfg, setCfg }) {
  const set = (k, v) => setCfg({ ...cfg, [k]: v });
  return (
    <div className="row cfg">
      <label>
        <input
          type="checkbox"
          checked={!!cfg.filters?.remote}
          onChange={(e) => set("filters", { ...cfg.filters, remote: e.target.checked || null })}
        />{" "}
        remote only
      </label>
    </div>
  );
}

export function Hit({ h, onMatch, refLabel }) {
  return (
    <div className="card small">
      <div className="row" style={{ justifyContent: "space-between" }}>
        <b>
          {refLabel && <span className="tag">{refLabel}</span>} {h.title} @ {h.company}
        </b>
        <span className="muted">score {h.score}</span>
      </div>
      <span className="muted">
        {h.location} {h.remote ? "· remote" : ""} {h.seniority && `· ${h.seniority}`} · {h.source}
      </span>
      {h.chunks.map((c) => (
        <div key={c.id} className="chunk">
          <span className="badge">{c.section}</span> {c.text}
        </div>
      ))}
      <div className="row">
        {h.url && (
          <a href={h.url} target="_blank" rel="noreferrer">
            Mở tin
          </a>
        )}
        {onMatch && (
          <button className="link blue" onClick={() => onMatch(h)}>
            Match với CV →
          </button>
        )}
      </div>
    </div>
  );
}

export function renderAnswer(text, sources) {
  return text.split(/(\[J\d+\])/g).map((part, i) => {
    const m = part.match(/\[J(\d+)\]/);
    if (!m) return part;
    const s = sources[Number(m[1]) - 1];
    return (
      <span key={i} className={s ? "cite" : "cite bad"} title={s ? `${s.title} @ ${s.company}` : "invalid citation"}>
        {part}
      </span>
    );
  });
}

export function PipelineDebug({ dbg }) {
  if (!dbg) return null;
  return (
    <details className="card">
      <summary>
        Pipeline: <code>hybrid (BM25 + vector, RRF)</code> ·{" "}
        {Object.entries(dbg.timings_ms || {})
          .map(([k, v]) => `${k} ${v}ms`)
          .join(" · ")}
      </summary>
      <pre>{JSON.stringify({ filters: dbg.filters }, null, 2)}</pre>
    </details>
  );
}
