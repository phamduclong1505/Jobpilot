import { useState } from "react";
import { api } from "../api";
import { Config, DEFAULT_CFG, IndexPanel, PipelineDebug, Usage, renderAnswer } from "./ragShared.jsx";

export default function AskPage() {
  const [q, setQ] = useState("");
  const [cfg, setCfg] = useState(DEFAULT_CFG);
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run() {
    setBusy(true);
    setError("");
    try {
      setAnswer(await api.ask(q, { ...cfg, k: 6 }));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  return (
    <section>
      <IndexPanel />
      <h2>Hỏi đáp trên corpus (RAG)</h2>
      <input
        className="wide"
        placeholder='vd. "Những job nào yêu cầu Kubernetes?"'
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onKeyDown={(e) => e.key === "Enter" && q && !busy && run()}
      />
      <Config cfg={cfg} setCfg={setCfg} />
      <div className="row">
        <button onClick={run} disabled={!q || busy}>
          {busy ? "Đang trả lời..." : "Ask (có trích dẫn)"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      <PipelineDebug dbg={answer?.retrieval} />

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
    </section>
  );
}
