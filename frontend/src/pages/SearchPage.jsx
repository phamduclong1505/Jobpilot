import { useEffect, useState } from "react";
import { api } from "../api";

const DEFAULT_CFG = { mode: "hybrid", rerank: "none", rewrite: false, multi_query: false, hyde: false, k: 10 };

function Usage({ u }) {
  if (!u) return null;
  return (
    <span className="muted">
      {u.llm_calls} LLM calls · {u.tokens} tokens · ${u.cost_usd}
    </span>
  );
}

function IndexPanel() {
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

function Config({ cfg, setCfg }) {
  const set = (k, v) => setCfg({ ...cfg, [k]: v });
  return (
    <div className="row cfg">
      <label>
        Retriever{" "}
        <select value={cfg.mode} onChange={(e) => set("mode", e.target.value)}>
          <option value="hybrid">hybrid (BM25 + vector, RRF)</option>
          <option value="bm25">BM25</option>
          <option value="vector">vector</option>
        </select>
      </label>
      <label>
        Rerank{" "}
        <select value={cfg.rerank} onChange={(e) => set("rerank", e.target.value)}>
          <option value="none">none</option>
          <option value="cross-encoder">cross-encoder</option>
          <option value="llm">LLM listwise</option>
        </select>
      </label>
      {["rewrite", "multi_query", "hyde"].map((k) => (
        <label key={k}>
          <input type="checkbox" checked={cfg[k]} onChange={(e) => set(k, e.target.checked)} /> {k}
        </label>
      ))}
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

function Hit({ h, onMatch, refLabel }) {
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

function renderAnswer(text, sources) {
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

export default function SearchPage({ model, onMatch }) {
  const [q, setQ] = useState("");
  const [cfg, setCfg] = useState(DEFAULT_CFG);
  const [res, setRes] = useState(null);
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  async function run(kind) {
    setBusy(kind);
    setError("");
    try {
      if (kind === "search") {
        setRes(await api.search(q, cfg));
        setAnswer(null);
      } else {
        setAnswer(await api.ask(q, { ...cfg, k: 6 }, model));
        setRes(null);
      }
    } catch (e) {
      setError(e.message);
    }
    setBusy("");
  }

  const dbg = res?.debug || answer?.retrieval;
  return (
    <section>
      <IndexPanel />
      <h2>Tìm kiếm & hỏi đáp trên corpus</h2>
      <input
        className="wide"
        placeholder='vd. "remote python backend with postgres" hoặc "Những job nào yêu cầu Kubernetes?"'
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && q && run("search")}
      />
      <Config cfg={cfg} setCfg={setCfg} />
      <div className="row">
        <button onClick={() => run("search")} disabled={!q || busy}>
          {busy === "search" ? "Đang tìm..." : "Search"}
        </button>
        <button onClick={() => run("ask")} disabled={!q || busy}>
          {busy === "ask" ? "Đang trả lời..." : "Ask (có trích dẫn)"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {dbg && (
        <details className="card">
          <summary>
            Pipeline: <code>{dbg.label}</code> ·{" "}
            {Object.entries(dbg.timings_ms || {})
              .map(([k, v]) => `${k} ${v}ms`)
              .join(" · ")}
          </summary>
          <pre>{JSON.stringify({ queries: dbg.queries, filters: dbg.filters, hyde: dbg.hyde }, null, 2)}</pre>
        </details>
      )}

      {answer && (
        <div className="card">
          <p className="muted">
            <Usage u={answer.usage} /> · citation coverage {answer.citations.citation_coverage}
            {answer.citations.invalid.length > 0 && ` · ⚠ invalid: ${answer.citations.invalid.join(",")}`}
          </p>
          <p className="answer">{renderAnswer(answer.answer, answer.sources)}</p>
          {answer.citations.uncited_sentences.length > 0 && (
            <p className="muted">⚠ {answer.citations.uncited_sentences.length} câu không có trích dẫn</p>
          )}
          <h4>Nguồn</h4>
          {answer.sources.map((s) => (
            <div key={s.ref} className="muted">
              [{s.ref}] {s.title} @ {s.company}
            </div>
          ))}
        </div>
      )}

      {res && (
        <>
          <p className="muted">
            {res.hits.length} kết quả · <Usage u={res.usage} />
          </p>
          {res.hits.map((h) => (
            <Hit key={h.job_id} h={h} onMatch={onMatch} />
          ))}
        </>
      )}
    </section>
  );
}
