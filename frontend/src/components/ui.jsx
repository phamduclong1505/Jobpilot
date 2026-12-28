import { useState } from "react";

const PATHS = {
  cv: "M7 3h7l5 5v13H7zM14 3v5h5M10 13h6M10 17h6",
  search: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14M16 16l5 5",
  ask: "M4 5h16v11H10l-5 4v-4H4zM8 9h8M8 12h5",
  match: "M4 20V10M10 20V4M16 20v-7M21 20H3",
  agent: "M3 12 21 4l-6 17-4-7z",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v4h16v-4",
  pin: "M12 21s7-6.5 7-11.5A7 7 0 0 0 5 9.500C5 14.500 12 21 12 21M12 7.500a2 2 0 1 0 0 4 2 2 0 0 0 0-4",
  out: "M14 4h6v6M20 4l-9 9M10 5H5v14h14v-5",
  check: "M5 12.500l4.500 4.500L19 7.500",
  minus: "M6 12h12",
};

export function Icon({ name, size = 20 }) {
  return (
    <svg className="icon" width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor"
      strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={PATHS[name]} />
    </svg>
  );
}

// Trang thai busy/error/data dung chung cho moi lan goi API
export function useRequest(fn) {
  const [data, setData] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function run(...args) {
    setBusy(true);
    setError("");
    try {
      setData(await fn(...args));
    } catch (e) {
      setData(null);
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }
  return { data, setData, busy, error, setError, run };
}

export function PageHead({ title, children }) {
  return (
    <div className="page-head">
      <h1>{title}</h1>
      <p>{children}</p>
    </div>
  );
}

export function ErrorBox({ children }) {
  return children ? <div className="error-box" role="alert">{children}</div> : null;
}

export function Loading({ label, rows = 3 }) {
  return (
    <div className="loading" role="status">
      <p><span className="spinner" /> {label}</p>
      {Array.from({ length: rows }, (_, i) => (
        <div key={i} className="skeleton" aria-hidden="true"><i /><i /><i /></div>
      ))}
    </div>
  );
}

export function NeedCv({ onOpenCv, children }) {
  return (
    <div className="empty">
      <Icon name="cv" size={32} />
      <h2>Bạn chưa thêm CV</h2>
      <p>{children}</p>
      <button className="btn primary" onClick={onOpenCv}>Thêm CV hoặc dùng CV demo</button>
    </div>
  );
}

export function Suggestions({ items, onPick, disabled }) {
  return (
    <div className="suggestions">
      <span>Gợi ý:</span>
      {items.map((s) => (
        <button key={s} type="button" disabled={disabled} onClick={() => onPick(s)}>{s}</button>
      ))}
    </div>
  );
}

// Chon noi dung mau; hoi truoc khi ghi de noi dung nguoi dung tu nhap
export function DemoPicker({ label, items, value, onPick, disabled, confirmText }) {
  function pick(text) {
    const own = value.trim() && !items.some((d) => d.text === value);
    if (!own || window.confirm(confirmText)) onPick(text);
  }
  return (
    <div className="suggestions">
      <span>{label}</span>
      {items.map((d) => (
        <button key={d.label} type="button" aria-pressed={value === d.text} disabled={disabled}
          onClick={() => pick(d.text)}>{d.label}</button>
      ))}
    </div>
  );
}

export function QueryBar({ label, placeholder, action, busy, onSubmit, suggestions }) {
  const [q, setQ] = useState("");
  const [remote, setRemote] = useState(false);
  const ready = q.trim().length >= 2 && !busy;
  const submit = (text) => onSubmit(text.trim(), remote ? { filters: { remote: true } } : {});
  return (
    <form className="query" onSubmit={(e) => { e.preventDefault(); if (ready) submit(q); }}>
      <div className="query-field">
        <Icon name="search" />
        <input type="search" aria-label={label} placeholder={placeholder} value={q} onChange={(e) => setQ(e.target.value)} />
        <button className="btn primary" disabled={!ready}>{action}</button>
      </div>
      <div className="query-opts">
        <label className="switch">
          <input type="checkbox" role="switch" checked={remote} onChange={(e) => setRemote(e.target.checked)} />
          <span>Chỉ việc làm từ xa</span>
        </label>
        <Suggestions items={suggestions} disabled={busy} onPick={(s) => { setQ(s); submit(s); }} />
      </div>
    </form>
  );
}

const scoreLevel = (n) => (n >= 50 ? "good" : "low"); // cung nguong voi classifier o backend

export function ScorePill({ score }) {
  return <span className={`score-pill ${scoreLevel(score)}`}>Phù hợp {score}/100</span>;
}

export function ScoreRing({ score }) {
  return (
    <div className={`ring ${scoreLevel(score)}`} role="img" aria-label={`${score} trên 100 điểm`}>
      <svg viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="60" cy="60" r="52" />
        <circle className="value" cx="60" cy="60" r="52" pathLength="100" strokeDasharray={`${score} 100`} />
      </svg>
      <div><b>{score}</b><span>/100</span></div>
    </div>
  );
}

// Model hay tra ve **dam**, *nghieng* va trich dan [J1] hoac 【J1】
export function RichText({ text, sources }) {
  return (
    <div className="answer">
      {(text || "").split(/(\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*|[[【]J\d+[\]】])/g).map((part, i) => {
        if (/^\*\*.+\*\*$/.test(part)) return <b key={i}>{part.slice(2, -2)}</b>;
        if (/^\*.+\*$/.test(part)) return <em key={i}>{part.slice(1, -1)}</em>;
        const m = sources && part.match(/^[[【]J(\d+)[\]】]$/);
        if (!m) return part;
        const s = sources[Number(m[1]) - 1];
        const title = s ? `${s.title}, ${s.company}` : "Trích dẫn không hợp lệ";
        return s?.url ? (
          <a key={i} className="cite" href={s.url} target="_blank" rel="noreferrer" title={title}>{m[1]}</a>
        ) : (
          <span key={i} className={s ? "cite" : "cite bad"} title={title}>{m[1]}</span>
        );
      })}
    </div>
  );
}

export function Usage({ u }) {
  if (!u) return null;
  return <p className="usage">{u.llm_calls} lần gọi LLM · {u.tokens?.toLocaleString()} token · ${u.cost_usd}</p>;
}
