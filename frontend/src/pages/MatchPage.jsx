import { useEffect, useState } from "react";
import { api } from "../api";
import { DemoPicker, ErrorBox, Icon, Loading, NeedCv, PageHead, ScoreRing, Usage, useRequest } from "../components/ui.jsx";
import { DEMO_JDS } from "../demo/index.js";

function SkillList({ title, items, kind }) {
  return (
    <div className={`skills ${kind}`}>
      <h3>{title} <span>{items.length}</span></h3>
      {items.length ? (
        <ul>{items.map((s, i) => <li key={i}><Icon name={kind === "has" ? "check" : "minus"} size={18} />{s}</li>)}</ul>
      ) : <p>Model không nêu mục nào.</p>}
    </div>
  );
}

function Result({ data }) {
  const r = data.result;
  const explained = r.summary || r.matched_skills.length > 0 || r.missing_skills.length > 0;
  return (
    <article className="panel">
      <div className="verdict">
        <ScoreRing score={r.score} />
        <div>
          <h2>{r.label === "Fit" ? "Phù hợp" : "Chưa phù hợp"}</h2>
          <p>{explained ? r.summary : "Có điểm số nhưng model không đưa ra được giải thích cho tin này."}</p>
        </div>
      </div>
      {explained && (
        <>
          <SkillList title="Bạn đã có" items={r.matched_skills} kind="has" />
          <SkillList title="Còn thiếu" items={r.missing_skills} kind="miss" />
        </>
      )}
      <Usage u={data.usage} />
    </article>
  );
}

export default function MatchPage({ resume, job, onOpenCv }) {
  const [jd, setJd] = useState("");
  const [picked, setPicked] = useState(null);
  const { data, setData, busy, error, setError, run } = useRequest(api.match);

  useEffect(() => {
    if (job) {
      setPicked(job);
      setData(null);
      setError("");
    }
  }, [job]);

  const hasCv = !!resume.trim();
  const submit = () => run({ resume, ...(picked ? { job_id: picked.job_id } : { jd }) });

  return (
    <>
      <PageHead title="CV của bạn hợp đến đâu?">
        So CV với một tin tuyển dụng để biết điểm phù hợp và những kỹ năng còn thiếu.
      </PageHead>
      {!hasCv ? <NeedCv onOpenCv={onOpenCv}>Thêm CV để so sánh với tin tuyển dụng.</NeedCv> : (
        <div className="split">
          <div className="stack">
            {picked ? (
              <div className="picked">
                <small>Tin đã chọn</small>
                <b>{picked.title}</b>
                <span>{picked.company}</span>
                <button className="btn quiet" disabled={busy} onClick={() => { setPicked(null); setData(null); }}>
                  Dán mô tả khác
                </button>
              </div>
            ) : (
              <>
                <DemoPicker label="Dùng tin demo:" items={DEMO_JDS} value={jd} disabled={busy}
                  confirmText="Thay mô tả hiện tại bằng tin demo?"
                  onPick={(text) => { setJd(text); setData(null); setError(""); }} />
                <label className="field">
                  Mô tả công việc
                  <textarea rows={14} placeholder="Dán nội dung tin tuyển dụng vào đây" value={jd}
                    onChange={(e) => setJd(e.target.value)} />
                </label>
              </>
            )}
            <div className="actions">
              <button className="btn primary" onClick={submit} disabled={busy || !(picked || jd.trim())}>
                {busy ? "Đang chấm..." : "Chấm điểm"}
              </button>
            </div>
            <ErrorBox>{error}</ErrorBox>
          </div>
          {busy ? <Loading label="Đang so sánh CV với tin tuyển dụng..." rows={2} />
            : data ? <Result data={data} />
            : <div className="placeholder">Điểm phù hợp và danh sách kỹ năng sẽ hiện ở đây.</div>}
        </div>
      )}
    </>
  );
}
