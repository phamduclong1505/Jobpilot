import { useEffect, useState } from "react";
import { api } from "../api";

export default function MatchPage({ resume, job }) {
  const [jd, setJd] = useState("");
  const [jobId, setJobId] = useState(null);
  const [match, setMatch] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (job) {
      setJobId(job.job_id);
      setJd("");
      setMatch(null);
    }
  }, [job]);

  const body = () => ({ resume, ...(jobId ? { job_id: jobId } : { jd }) });

  async function run() {
    setBusy(true);
    setError("");
    try {
      setMatch(await api.match(body()));
    } catch (e) {
      setError(e.message);
    }
    setBusy(false);
  }

  if (!resume) return <p>Hãy nhập CV ở tab 1 trước.</p>;
  const r = match?.result;
  const ready = jobId || jd.trim();

  return (
    <section>
      <h2>Match CV ↔ JD theo từng yêu cầu</h2>
      {jobId ? (
        <p>
          Job từ index: <b>{job?.title} @ {job?.company}</b>{" "}
          <button className="link" onClick={() => setJobId(null)}>
            (dán JD khác)
          </button>
        </p>
      ) : (
        <textarea rows={10} placeholder="Dán Job Description..." value={jd} onChange={(e) => setJd(e.target.value)} />
      )}
      <div className="row">
        <button onClick={run} disabled={!ready || busy}>
          {busy ? "Đang chấm..." : "Chấm điểm"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {r && (
        <div className="card">
          <p className="muted">
            {match.usage.llm_calls} LLM calls · {match.usage.tokens} tokens · ${match.usage.cost_usd}
          </p>
          <h3>
            {r.label} — {r.score}/100
          </h3>
          <p>{r.summary}</p>
          <p>
            <b>Khớp:</b> {r.matched_skills.join(", ") || "—"}
          </p>
          <p>
            <b>Thiếu:</b> {r.missing_skills.join(", ") || "—"}
          </p>
        </div>
      )}

    </section>
  );
}
