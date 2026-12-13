import { useState } from "react";
import { api } from "../api";
import { Config, DEFAULT_CFG, Hit, IndexPanel, PipelineDebug, Usage } from "./ragShared.jsx";

export default function SearchPage({ onMatch }) {
  const [q, setQ] = useState("");
  const [cfg, setCfg] = useState(DEFAULT_CFG);
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    try {
      setRes(await api.search(q, cfg));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  return (
    <section>
      <IndexPanel />
      <h2>Tìm kiếm job trên corpus</h2>
      <input
        className="wide"
        placeholder='vd. "remote python backend with postgres"'
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && q && !busy && run()}
      />
      <Config cfg={cfg} setCfg={setCfg} />
      <div className="row">
        <button onClick={run} disabled={!q || busy}>
          {busy ? "Đang tìm..." : "Search"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      <PipelineDebug dbg={res?.debug} />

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
