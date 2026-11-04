import { useState } from "react";
import { api } from "../api";

export default function MatchPage({ resume, model }) {
  const [jd, setJd] = useState("");
  const [company, setCompany] = useState("");
  const [role, setRole] = useState("");
  const [match, setMatch] = useState(null);
  const [letter, setLetter] = useState("");
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);

  async function run(kind) {
    setLoading(kind);
    setError("");
    try {
      if (kind === "match") {
        setMatch(await api.match(resume, jd, model));
        setSaved(false);
      } else {
        const res = await api.coverLetter(resume, jd, model);
        setLetter(res.result);
      }
    } catch (err) {
      setError(err.message);
    }
    setLoading("");
  }

  async function save() {
    await api.createApp({ company, role, score: match?.result?.score ?? null });
    setSaved(true);
  }

  if (!resume) return <p>Hãy nhập CV ở tab 1 trước.</p>;

  const r = match?.result;
  return (
    <section>
      <h2>So khớp với Job Description</h2>
      <div className="row">
        <input placeholder="Công ty" value={company} onChange={(e) => setCompany(e.target.value)} />
        <input placeholder="Vị trí" value={role} onChange={(e) => setRole(e.target.value)} />
      </div>
      <textarea
        rows={10}
        placeholder="Dán Job Description vào đây..."
        value={jd}
        onChange={(e) => setJd(e.target.value)}
      />
      <div className="row">
        <button onClick={() => run("match")} disabled={!jd || loading}>
          {loading === "match" ? "Đang chấm..." : "Chấm điểm"}
        </button>
        <button onClick={() => run("letter")} disabled={!jd || loading}>
          {loading === "letter" ? "Đang viết..." : "Viết cover letter"}
        </button>
      </div>
      {error && <p className="error">{error}</p>}

      {r && (
        <div className="card">
          <p className="muted">
            {match.model} · {match.latency}s
          </p>
          <h3>
            {r.label} — {r.score}/100
          </h3>
          <p>{r.reason}</p>
          <p>
            <b>Có:</b> {(r.matched_skills || []).join(", ") || "—"}
          </p>
          <p>
            <b>Thiếu:</b> {(r.missing_skills || []).join(", ") || "—"}
          </p>
          <button onClick={save} disabled={!company || !role || saved}>
            {saved ? "Đã lưu ✓" : "Lưu vào Applications"}
          </button>
        </div>
      )}

      {letter && (
        <div className="card">
          <h3>Cover letter</h3>
          <pre className="letter">{letter}</pre>
        </div>
      )}
    </section>
  );
}
