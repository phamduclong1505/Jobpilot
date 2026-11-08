import { useEffect, useState } from "react";
import { api } from "../api";

function Feedback({ t }) {
  if (t.score == null) return null;
  return (
    <div className="feedback">
      <b>{t.score}/10</b> — {t.feedback}
      {t.improvements?.length > 0 && (
        <div>
          <b>Cải thiện:</b> {t.improvements.join("; ")}
        </div>
      )}
      {t.sample_answer && (
        <details>
          <summary>Câu trả lời mẫu</summary>
          <p>{t.sample_answer}</p>
        </details>
      )}
    </div>
  );
}

export default function InterviewPage({ resume, model }) {
  const [jd, setJd] = useState("");
  const [role, setRole] = useState("");
  const [num, setNum] = useState(5);
  const [lang, setLang] = useState("Vietnamese");
  const [iv, setIv] = useState(null);
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState("");
  const [error, setError] = useState("");
  const [history, setHistory] = useState([]);

  useEffect(() => {
    api.interviews().then(setHistory).catch(() => {});
  }, [iv?.status]);

  async function call(kind, fn) {
    setLoading(kind);
    setError("");
    try {
      setIv(await fn());
    } catch (e) {
      setError(e.message);
    }
    setLoading("");
  }

  const start = () =>
    call("start", () => api.startInterview({ jd, resume, role, num_questions: num, language: lang, model }));
  const send = () =>
    call("answer", async () => {
      const r = await api.answerInterview(iv.id, answer);
      setAnswer("");
      return r;
    });

  if (!iv) {
    return (
      <section>
        <h2>Phỏng vấn mô phỏng</h2>
        <p className="muted">AI lập câu hỏi theo JD, chấm từng câu trả lời, có thể hỏi vặn thêm, cuối buổi tổng kết.</p>
        <div className="row">
          <input placeholder="Vị trí" value={role} onChange={(e) => setRole(e.target.value)} />
          <label>
            Số câu{" "}
            <input type="number" min={1} max={10} value={num} onChange={(e) => setNum(+e.target.value)} style={{ width: 60 }} />
          </label>
          <select value={lang} onChange={(e) => setLang(e.target.value)}>
            <option>Vietnamese</option>
            <option>English</option>
          </select>
        </div>
        <textarea rows={8} placeholder="Dán Job Description..." value={jd} onChange={(e) => setJd(e.target.value)} />
        <button onClick={start} disabled={!jd || loading}>
          {loading ? "Đang chuẩn bị câu hỏi..." : "Bắt đầu phỏng vấn"}
        </button>
        {!resume && <p className="muted">Mẹo: nhập CV ở tab 1 để câu hỏi sát hồ sơ hơn.</p>}
        {error && <p className="error">{error}</p>}
        {history.length > 0 && (
          <div className="card">
            <h3>Buổi trước</h3>
            {history.map((h) => (
              <div key={h.id}>
                <button className="link" style={{ color: "#2563eb" }}
                  onClick={() => call("load", () => api.getInterview(h.id))}>
                  #{h.id} {h.role || "(không tên)"} · {h.status}
                  {h.overall_score != null && ` · ${h.overall_score}/100`}
                </button>
              </div>
            ))}
          </div>
        )}
      </section>
    );
  }

  const s = iv.summary;
  const mainDone = iv.turns.filter((t) => t.kind === "main" && t.answer != null).length;
  return (
    <section>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <h2>Phỏng vấn: {iv.role || "mô phỏng"}</h2>
        <div className="row">
          {iv.status === "active" && (
            <button onClick={() => call("finish", () => api.finishInterview(iv.id))} disabled={!!loading}>
              {loading === "finish" ? "Đang tổng kết..." : "Kết thúc & tổng kết"}
            </button>
          )}
          <button onClick={() => setIv(null)}>Buổi mới</button>
        </div>
      </div>
      <p className="muted">
        {iv.model} · đã trả lời {mainDone}/{iv.total_planned} câu chính
      </p>

      <div className="chat">
        {iv.turns.map((t, i) => (
          <div key={i} className="chat">
            <div className="bubble q">
              {t.kind === "follow_up" ? "↪ " : ""}
              {t.question}
              {t.focus && <div className="muted">{t.type} · {t.focus}</div>}
            </div>
            {t.answer != null && <div className="bubble a">{t.answer}</div>}
            <Feedback t={t} />
          </div>
        ))}
      </div>

      {iv.status === "active" && (
        <>
          <textarea rows={5} placeholder="Câu trả lời của bạn..." value={answer} onChange={(e) => setAnswer(e.target.value)} />
          <button onClick={send} disabled={!answer.trim() || !!loading}>
            {loading === "answer" ? "Đang chấm..." : "Gửi câu trả lời"}
          </button>
        </>
      )}
      {error && <p className="error">{error}</p>}

      {s && (
        <div className="card">
          <h3>
            Tổng kết: {s.overall_score}/100 — {s.verdict}
          </h3>
          <p>{s.summary}</p>
          <p><b>Điểm mạnh:</b> {(s.top_strengths || []).join("; ")}</p>
          <p><b>Cần cải thiện:</b> {(s.focus_areas || []).join("; ")}</p>
          <b>Kế hoạch ôn:</b>
          <ul>{(s.study_plan || []).map((x, i) => <li key={i}>{x}</li>)}</ul>
        </div>
      )}
    </section>
  );
}
