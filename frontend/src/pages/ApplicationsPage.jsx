import { useEffect, useState } from "react";
import { api } from "../api";

const STATUSES = ["saved", "applied", "interview", "offer", "rejected"];
const EMPTY = { company: "", role: "", url: "", contact: "", notes: "", jd: "", status: "saved", next_follow_up: "" };

function EditModal({ initial, onClose, onSaved }) {
  const [f, setF] = useState({ ...EMPTY, ...initial, next_follow_up: initial.next_follow_up?.slice(0, 10) || "" });
  const set = (k) => (e) => setF({ ...f, [k]: e.target.value });

  async function save() {
    const body = {
      company: f.company,
      role: f.role,
      url: f.url,
      contact: f.contact,
      notes: f.notes,
      jd: f.jd,
      status: f.status,
      next_follow_up: f.next_follow_up ? `${f.next_follow_up}T00:00:00` : null,
    };
    if (f.id) await api.updateApp(f.id, body);
    else await api.createApp(body);
    onSaved();
  }

  return (
    <div className="modal-bg" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h3>{f.id ? "Sửa đơn ứng tuyển" : "Thêm đơn ứng tuyển"}</h3>
        <div className="grid2">
          <label>Công ty<input value={f.company} onChange={set("company")} /></label>
          <label>Vị trí<input value={f.role} onChange={set("role")} /></label>
          <label>Link<input value={f.url} onChange={set("url")} /></label>
          <label>Liên hệ (recruiter/email)<input value={f.contact} onChange={set("contact")} /></label>
          <label>
            Trạng thái
            <select value={f.status} onChange={set("status")}>
              {STATUSES.map((s) => <option key={s}>{s}</option>)}
            </select>
          </label>
          <label>Ngày follow-up<input type="date" value={f.next_follow_up} onChange={set("next_follow_up")} /></label>
        </div>
        <textarea rows={3} placeholder="Ghi chú" value={f.notes} onChange={set("notes")} />
        <textarea rows={4} placeholder="Job description" value={f.jd} onChange={set("jd")} />
        <div className="row">
          <button onClick={save} disabled={!f.company || !f.role}>Lưu</button>
          <button onClick={onClose}>Hủy</button>
        </div>
      </div>
    </div>
  );
}

export default function ApplicationsPage({ model }) {
  const [apps, setApps] = useState([]);
  const [reminders, setReminders] = useState([]);
  const [error, setError] = useState("");
  const [editing, setEditing] = useState(null);
  const [dragOver, setDragOver] = useState("");
  const [agent, setAgent] = useState(null);
  const [running, setRunning] = useState(false);
  const [cron, setCron] = useState(null);

  const load = () => {
    api.listApps().then(setApps).catch((e) => setError(e.message));
    api.reminders().then(setReminders).catch(() => {});
  };

  useEffect(() => {
    load();
    api.schedule().then((d) => setCron(d.followup_cron)).catch(() => {});
  }, []);

  async function move(id, status) {
    await api.updateApp(id, { status });
    load();
  }

  async function remove(id) {
    if (!confirm("Xóa đơn này?")) return;
    await api.deleteApp(id);
    load();
  }

  async function runAgent() {
    setRunning(true);
    setError("");
    try {
      setAgent(await api.runFollowup(model));
      load();
    } catch (e) {
      setError(e.message);
    }
    setRunning(false);
  }

  const byId = Object.fromEntries(apps.map((a) => [a.id, a]));
  const remindCount = (id) => reminders.filter((r) => r.app_id === id).length;

  return (
    <section>
      <div className="row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <h2>Theo dõi ứng tuyển</h2>
        <div className="row">
          <button onClick={() => setEditing({})}>+ Thêm</button>
          <button onClick={runAgent} disabled={running}>
            {running ? "Agent đang xem..." : "Agent nhắc follow-up"}
          </button>
        </div>
      </div>
      <p className="muted">
        Kéo thả thẻ giữa các cột. Cron follow-up: {cron ? `${cron} (UTC)` : "tắt"}.
      </p>
      {error && <p className="error">{error}</p>}

      {agent && (
        <div className="card">
          <p className="muted">{agent.model} · {agent.trace.length} tool call</p>
          <p>{agent.final}</p>
        </div>
      )}

      {reminders.length > 0 && (
        <div className="card">
          <h3>Nhắc việc ({reminders.length})</h3>
          {reminders.map((r) => (
            <div key={r.id} className="feedback" style={{ marginBottom: 8 }}>
              <b>{byId[r.app_id]?.company} — {byId[r.app_id]?.role}</b>{" "}
              <span className="muted">hạn {r.due_at.slice(0, 10)}</span>
              <div>{r.message}</div>
              {r.email_draft && (
                <details>
                  <summary>Email nháp</summary>
                  <pre className="letter">{r.email_draft}</pre>
                  <button onClick={() => navigator.clipboard.writeText(r.email_draft)}>Copy</button>
                </details>
              )}
              <button className="link" style={{ color: "#2563eb" }}
                onClick={() => api.updateReminder(r.id, { done: true }).then(load)}>
                Xong ✓
              </button>
            </div>
          ))}
        </div>
      )}

      <div className="board">
        {STATUSES.map((s) => (
          <div
            key={s}
            className={`column ${dragOver === s ? "drop" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(s);
            }}
            onDragLeave={() => setDragOver("")}
            onDrop={(e) => {
              setDragOver("");
              const id = Number(e.dataTransfer.getData("id"));
              if (id && byId[id]?.status !== s) move(id, s);
            }}
          >
            <h4>{s} ({apps.filter((a) => a.status === s).length})</h4>
            {apps
              .filter((a) => a.status === s)
              .map((a) => (
                <div
                  key={a.id}
                  className="card small"
                  draggable
                  onDragStart={(e) => e.dataTransfer.setData("id", a.id)}
                >
                  <b>{a.company}</b>
                  <div>{a.role}</div>
                  {a.score != null && <div className="muted">Điểm: {a.score}</div>}
                  {a.next_follow_up && <div className="muted">Follow-up: {a.next_follow_up.slice(0, 10)}</div>}
                  {remindCount(a.id) > 0 && <span className="badge">🔔 {remindCount(a.id)}</span>}
                  <div className="row">
                    <button className="link" style={{ color: "#2563eb" }} onClick={() => setEditing(a)}>
                      Sửa
                    </button>
                    <button className="link" onClick={() => remove(a.id)}>Xóa</button>
                  </div>
                </div>
              ))}
          </div>
        ))}
      </div>

      {editing && (
        <EditModal
          initial={editing}
          onClose={() => setEditing(null)}
          onSaved={() => {
            setEditing(null);
            load();
          }}
        />
      )}
    </section>
  );
}
