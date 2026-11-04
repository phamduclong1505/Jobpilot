import { useState } from "react";
import { api } from "../api";

export default function CvPage({ resume, setResume, model }) {
  const [parsed, setParsed] = useState(null);
  const [meta, setMeta] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function onUpload(e) {
    const file = e.target.files[0];
    if (!file) return;
    setError("");
    try {
      const { text } = await api.extractText(file);
      setResume(text);
    } catch (err) {
      setError(err.message);
    }
  }

  async function onParse() {
    setLoading(true);
    setError("");
    try {
      const res = await api.parseCv(resume, model);
      setParsed(res.result);
      setMeta(res);
    } catch (err) {
      setError(err.message);
    }
    setLoading(false);
  }

  return (
    <section>
      <h2>CV của bạn</h2>
      <input type="file" accept=".pdf,.txt" onChange={onUpload} />
      <textarea
        rows={12}
        placeholder="Upload PDF hoặc dán nội dung CV vào đây..."
        value={resume}
        onChange={(e) => setResume(e.target.value)}
      />
      <button onClick={onParse} disabled={!resume || loading}>
        {loading ? "Đang phân tích..." : "Phân tích CV"}
      </button>
      {error && <p className="error">{error}</p>}

      {parsed && (
        <div className="card">
          <p className="muted">
            {meta.model} · {meta.latency}s
          </p>
          <h3>
            {parsed.name} — {parsed.title}
          </h3>
          <p>Kinh nghiệm: {parsed.years_experience} năm</p>
          <div className="tags">
            {(parsed.skills || []).map((s) => (
              <span key={s} className="tag">
                {s}
              </span>
            ))}
          </div>
          <details>
            <summary>JSON đầy đủ</summary>
            <pre>{JSON.stringify(parsed, null, 2)}</pre>
          </details>
        </div>
      )}
    </section>
  );
}
