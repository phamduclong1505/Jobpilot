import { useState } from "react";
import { api } from "../api";
import { ErrorBox, Loading, NeedCv, PageHead, RichText, ScorePill, Suggestions, useRequest } from "../components/ui.jsx";

const STOP_LABEL = {
  done: "Hoàn thành",
  max_steps: "Hết số bước",
  max_tokens: "Hết token",
  max_cost: "Hết ngân sách",
  timeout: "Hết thời gian",
};

const TOOL_LABEL = {
  search_jobs: "Tìm việc",
  get_job: "Đọc chi tiết tin",
  match_resume: "Chấm CV",
  shortlist: "Chọn danh sách rút gọn",
};

// Bo nho dai han van chay o backend nhung khong hien tren giao dien
const HIDDEN_TOOLS = new Set(["remember", "recall_memory"]);

function Meter({ label, used, max, fmt = (v) => v }) {
  const pct = max ? Math.min(100, (used / max) * 100) : 0;
  return (
    <div className="meter">
      <div><span>{label}</span><span><b>{fmt(used)}</b> / {fmt(max)}</span></div>
      <div className="bar"><i className={pct >= 75 ? "warn" : ""} style={{ width: `${pct}%` }} /></div>
    </div>
  );
}

function Resources({ res: { budget: b, usage: u, steps } }) {
  return (
    <div className="meters">
      <Meter label="Bước" used={steps} max={b.max_steps} />
      <Meter label="Token" used={u.tokens} max={b.max_tokens} fmt={(v) => v.toLocaleString()} />
      <Meter label="Chi phí" used={u.cost_usd} max={b.max_cost_usd} fmt={(v) => `$${Number(v).toFixed(4)}`} />
      <Meter label="Thời gian" used={u.wall_s} max={b.timeout_s} fmt={(v) => `${Math.round(v)}s`} />
    </div>
  );
}

// e.result bi backend cat con 500 ky tu nen co the khong parse duoc JSON -> doc bang regex
const STR = '"((?:[^"\\\\]|\\\\.)*)"';
const unquote = (s) => {
  try {
    return JSON.parse(`"${s}"`);
  } catch {
    return s;
  }
};

function jobTitles(res) {
  const names = new Map(res.shortlist.map((j) => [j.job_id, `${j.title}, ${j.company}`]));
  const re = new RegExp(`"job_id": ${STR}, "title": ${STR}, "company": ${STR}`, "g");
  for (const e of res.trace) {
    if (e.kind !== "tool") continue;
    for (const [, id, title, company] of (e.result || "").matchAll(re)) names.set(id, `${unquote(title)}, ${unquote(company)}`);
  }
  return names;
}

// Chi hien thong tin nguoi dung hieu duoc; bo k, job_id va cac tham so ky thuat khac
function describe(e, names) {
  const a = e.args && typeof e.args === "object" ? e.args : {};
  if (e.name === "search_jobs") {
    const seniority = [].concat(a.seniority || []).join(", ");
    return [a.query && `“${a.query}”`, a.remote && "làm từ xa", a.location, seniority].filter(Boolean).join(" · ");
  }
  if (e.name === "match_resume") {
    const score = e.ok && (e.result || "").match(/"score": (\d+)/);
    return [names.get(a.job_id), score && `${score[1]}/100 điểm`].filter(Boolean).join(" · ");
  }
  if (e.name === "get_job") return names.get(a.job_id) || "";
  if (e.name === "shortlist") return [].concat(a.items || []).map((x) => names.get(x?.job_id)).filter(Boolean).join(" · ");
  return "";
}

function TraceItem({ e, names }) {
  if (e.kind === "tool") {
    const status = e.blocked ? "Bị chặn" : e.ok ? "Xong" : "Lỗi";
    return (
      <div className="tool">
        <b>{TOOL_LABEL[e.name] || "Công cụ khác"}</b>
        <span className={`chip ${e.ok && !e.blocked ? "accent" : "warn"}`}>{status}</span>
        <small>{(e.ms / 1000).toFixed(1)}s</small>
        <p>{describe(e, names)}</p>
      </div>
    );
  }
  if (e.kind === "llm") {
    return (
      <>
        <p>{e.tool_calls?.length ? "Chọn bước tiếp theo" : "Viết câu trả lời"}</p>
        <small>{e.tokens.toLocaleString()} token · ${e.cost} · {e.latency}s</small>
      </>
    );
  }
  if (e.kind === "stop") return <p className="warn-text">Dừng sớm: {STOP_LABEL[e.reason] || e.reason}. Chuyển sang tổng kết.</p>;
  return <p className="warn-text">Một bước bị lỗi, trợ lý thử lại.</p>; // tool_rejected
}

function visibleTrace(trace) {
  return trace.filter((e) => {
    if (e.kind === "memory" || (e.kind === "tool" && HIDDEN_TOOLS.has(e.name))) return false;
    const calls = e.tool_calls || [];
    return !(e.kind === "llm" && calls.length > 0 && calls.every((n) => HIDDEN_TOOLS.has(n)));
  });
}

// Model hay chep ca job_id (10 ky tu hex) vao cau tra loi
const stripJobIds = (text) =>
  (text || "")
    .replace(/[ \t]*[([]\s*(?:job[_ ]?id\s*[:=]?\s*)?`?[0-9a-f]{10}`?\s*[)\]]/gi, "")
    .replace(/[ \t]*\bjob[_ ]?id\s*[:=]?\s*`?[0-9a-f]{10}\b`?/gi, "");

function Result({ res }) {
  const done = res.stopped === "done";
  const names = jobTitles(res);
  return (
    <div className="stack results">
      <article className="panel">
        <div className="panel-head">
          <h2>Kết quả</h2>
          <span className={`chip ${done ? "accent" : "warn"}`}>{STOP_LABEL[res.stopped] || res.stopped}</span>
        </div>
        <RichText text={stripJobIds(res.final)} />
      </article>

      {res.shortlist.length > 0 && (
        <div>
          <h2>Việc nên ứng tuyển</h2>
          <div className="jobs">
            {res.shortlist.map((s) => (
              <article key={s.job_id} className="job">
                <div className="job-main">
                  <h3>{s.url ? <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a> : s.title}</h3>
                  <p className="job-company">{[s.company, s.location].filter(Boolean).join(" · ")}</p>
                  {s.reason && <p className="job-snippet">{s.reason}</p>}
                </div>
                {s.match != null && <div className="job-actions"><ScorePill score={s.match} /></div>}
              </article>
            ))}
          </div>
        </div>
      )}

      <details className="panel tech">
        <summary>Xem trợ lý đã làm gì</summary>
        {res.budget && <Resources res={res} />}
        <ol className="trace">
          {visibleTrace(res.trace).map((e, i) => <li key={i}><TraceItem e={e} names={names} /></li>)}
        </ol>
      </details>
    </div>
  );
}

export default function AgentPage({ resume, onOpenCv }) {
  const [request, setRequest] = useState("");
  const { data, busy, error, run } = useRequest(api.runAgent);

  return (
    <>
      <PageHead title="Để trợ lý tìm việc giúp bạn">
        Nói điều bạn muốn. Trợ lý sẽ tìm tin, chấm CV với tin tốt nhất và gửi lại danh sách rút gọn.
      </PageHead>
      {!resume.trim() ? <NeedCv onOpenCv={onOpenCv}>Trợ lý cần CV để chọn việc hợp với bạn.</NeedCv> : (
        <>
          <form className="composer" onSubmit={(e) => { e.preventDefault(); run({ resume, request }); }}>
            <textarea rows={3} aria-label="Yêu cầu cho trợ lý" value={request} onChange={(e) => setRequest(e.target.value)}
              placeholder="Bạn đang tìm công việc thế nào? Bỏ trống để trợ lý tự chọn theo CV." />
            <button className="btn primary" disabled={busy}>{busy ? "Đang chạy..." : "Bắt đầu tìm"}</button>
          </form>
          <Suggestions disabled={busy} onPick={setRequest}
            items={["Tìm 3 job remote về LLM/RAG, chấm job tốt nhất", "Tìm job backend Python cho junior"]} />
          <ErrorBox>{error}</ErrorBox>
          {busy && <Loading label="Trợ lý đang tìm và so sánh..." rows={2} />}
          {!busy && data && <Result res={data} />}
        </>
      )}
    </>
  );
}
