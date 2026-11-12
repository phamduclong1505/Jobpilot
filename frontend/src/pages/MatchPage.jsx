import { useEffect, useState } from "react";
import { api } from "../api";

const STATUS = { met: "✅ met", partial: "🟡 partial", missing: "❌ missing" };

export default function MatchPage({ resume, model, job }) {
  const [jd, setJd] = useState("");
  const [jobId, setJobId] = useState(null);
  const [match, setMatch] = useState(null);
  const [letter, setLetter] = useState(null);
  const [reflect, setReflect] = useState(true);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    if (job) {
      setJobId(job.job_id);
      setJd("");
      setMatch(null);
      setLetter(null);
    }
  }, [job]);

  const body = () => ({ resume, model, reflect, ...(jobId ? { job_id: jobId } : { jd }) });

  async function run(kind) {
    setBusy(kind);
    setError("");
    try {
      if (kind === "match") setMatch(await api.match(body()));
      else setLetter(await api.coverLetter(body()));
    } catch (e) {
      setError(e.message);
    }
    setBusy("");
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
        <button onClick={() => run("match")} disabled={!ready || busy}>
          {busy === "match" ? "Đang chấm..." : "Chấm điểm"}
        </button>
        <button onClick={() => run("letter")} disabled={!ready || busy}>
          {busy === "letter" ? "Đang viết..." : "Viết cover letter"}
        </button>
        <label>
          <input type="checkbox" checked={reflect} onChange={(e) => setReflect(e.target.checked)} /> reflection
          (critic + revise)
        </label>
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
          <p className="muted">
            met {r.coverage.met} · partial {r.coverage.partial} · missing {r.coverage.missing} (requirements ×1,
            nice-to-have ×0.5)
          </p>
          <p>{r.summary}</p>
          <p>
            <b>Thiếu:</b> {r.missing_skills.join(", ") || "—"}
          </p>
          <table>
            <thead>
              <tr>
                <th>Yêu cầu</th>
                <th>Kết luận</th>
                <th>Bằng chứng trong CV</th>
              </tr>
            </thead>
            <tbody>
              {r.requirements.map((q) => (
                <tr key={q.id}>
                  <td>
                    {q.section === "nice_to_have" && <span className="badge">nice</span>} {q.requirement}
                  </td>
                  <td>
                    {STATUS[q.status]}
                    {q.guard && <div className="error small">{q.guard}</div>}
                    <div className="muted">{q.note}</div>
                  </td>
                  <td>
                    {q.evidence.map((e) => (
                      <div key={e.ref} className="muted">
                        [{e.ref}] {e.text}
                      </div>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {letter && (
        <div className="card">
          <h3>
            Cover letter{" "}
            {letter.result.passed != null && (
              <span className="muted">
                {letter.result.passed ? "✓ qua review" : "⚠ chưa đạt ngưỡng"} sau {letter.result.rounds.length} vòng
              </span>
            )}
          </h3>
          <pre className="letter">{letter.result.final}</pre>
          {letter.result.rounds.map((rd) => (
            <details key={rd.round}>
              <summary>
                Vòng {rd.round}: {Object.entries(rd.critique.scores).map(([k, v]) => `${k} ${v}`).join(" · ")}
                {rd.critique.fabricated_claims.length > 0 && ` · ⚠ ${rd.critique.fabricated_claims.length} claim bịa`}
              </summary>
              <pre className="letter">{rd.draft}</pre>
              <ul>
                {rd.critique.fabricated_claims.map((c, i) => (
                  <li key={i} className="error">
                    {c}
                  </li>
                ))}
                {rd.critique.fixes.map((c, i) => (
                  <li key={`f${i}`}>{c}</li>
                ))}
              </ul>
            </details>
          ))}
        </div>
      )}
    </section>
  );
}
