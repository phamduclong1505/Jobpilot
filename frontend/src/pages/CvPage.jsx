import { useState } from "react";
import { api } from "../api";
import { DemoPicker, ErrorBox, Icon, PageHead } from "../components/ui.jsx";
import { DEMO_CVS } from "../demo/index.js";

export default function CvPage({ resume, setResume }) {
  const [draft, setDraft] = useState(resume); // chi thanh CV dung trong app khi bam Luu
  const [reading, setReading] = useState(false);
  const [over, setOver] = useState(false);
  const [error, setError] = useState("");

  const dirty = draft !== resume;

  async function onFile(file) {
    if (!file || reading) return;
    if (!/\.(pdf|txt)$/i.test(file.name)) {
      setError("Chỉ hỗ trợ file PDF hoặc TXT.");
      return;
    }
    setError("");
    setReading(true);
    try {
      setDraft((await api.extractText(file)).text);
    } catch (e) {
      setError(e.message);
    }
    setReading(false);
  }

  return (
    <>
      <PageHead title="CV của tôi">CV được lưu trong trình duyệt này và dùng khi chấm điểm hoặc chạy trợ lý.</PageHead>
      <div className="split cv-split">
        <div className="stack">
          <label
            className={`drop ${over ? "over" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setOver(true); }}
            onDragLeave={() => setOver(false)}
            onDrop={(e) => { e.preventDefault(); setOver(false); onFile(e.dataTransfer.files[0]); }}
          >
            <input type="file" accept=".pdf,.txt" disabled={reading}
              onChange={(e) => { onFile(e.target.files[0]); e.target.value = ""; }} />
            <Icon name="upload" size={24} />
            <span><b>{reading ? "Đang đọc file..." : "Chọn hoặc kéo thả CV vào đây"}</b><small>PDF hoặc TXT</small></span>
          </label>
          <DemoPicker label="Chưa có CV? Dùng CV demo:" items={DEMO_CVS} value={draft} disabled={reading}
            confirmText="Thay CV hiện tại bằng CV demo?" onPick={(text) => { setDraft(text); setError(""); }} />
          <ErrorBox>{error}</ErrorBox>
        </div>
        <div className="stack">
          <label className="field">
            Nội dung CV
            <textarea rows={18} placeholder="Hoặc dán nội dung CV vào đây" value={draft} disabled={reading}
              onChange={(e) => setDraft(e.target.value)} />
          </label>
          <div className="actions">
            <button className="btn primary" onClick={() => setResume(draft)} disabled={!draft.trim() || !dirty || reading}>
              Lưu CV
            </button>
            {(draft || resume) && (
              <button className="btn quiet" disabled={reading} onClick={() => { setDraft(""); setResume(""); }}>Xóa CV</button>
            )}
            <span className={`save-state ${dirty ? "warn-text" : ""}`} role="status">
              {dirty ? "Có thay đổi chưa lưu" : resume && <><Icon name="check" size={18} /> Đã lưu</>}
            </span>
          </div>
        </div>
      </div>
    </>
  );
}
