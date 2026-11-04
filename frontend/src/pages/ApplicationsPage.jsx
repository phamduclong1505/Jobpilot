import { useEffect, useState } from "react";
import { api } from "../api";

const STATUSES = ["saved", "applied", "interview", "offer", "rejected"];

export default function ApplicationsPage() {
  const [apps, setApps] = useState([]);
  const [error, setError] = useState("");

  const load = () => api.listApps().then(setApps).catch((e) => setError(e.message));

  useEffect(() => {
    load();
  }, []);

  async function move(id, status) {
    await api.updateApp(id, status);
    load();
  }

  async function remove(id) {
    await api.deleteApp(id);
    load();
  }

  return (
    <section>
      <h2>Theo dõi ứng tuyển</h2>
      {error && <p className="error">{error}</p>}
      <div className="board">
        {STATUSES.map((s) => (
          <div key={s} className="column">
            <h4>{s}</h4>
            {apps
              .filter((a) => a.status === s)
              .map((a) => (
                <div key={a.id} className="card small">
                  <b>{a.company}</b>
                  <div>{a.role}</div>
                  {a.score != null && <div className="muted">Điểm: {a.score}</div>}
                  <select value={a.status} onChange={(e) => move(a.id, e.target.value)}>
                    {STATUSES.map((x) => (
                      <option key={x}>{x}</option>
                    ))}
                  </select>
                  <button className="link" onClick={() => remove(a.id)}>
                    Xóa
                  </button>
                </div>
              ))}
          </div>
        ))}
      </div>
    </section>
  );
}
