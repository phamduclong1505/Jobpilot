const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(BASE + path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const d = data.detail;
    throw new Error(typeof d === "string" ? d : d ? JSON.stringify(d) : `HTTP ${res.status}`);
  }
  return data;
}

const post = (path, body) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const api = {
  models: () => request("/api/models"),
  stats: () => request("/api/index/stats"),
  ingest: (queries, per_query) => post("/api/index/ingest", { queries, per_query }),

  extractText: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/api/cv/extract-text", { method: "POST", body: form });
  },
  parseCv: (resume, model) => post("/api/cv/parse", { resume, model }),

  search: (query, config) => post("/api/search", { query, config }),
  ask: (query, config, model) => post("/api/ask", { query, config, model }),

  match: (body) => post("/api/match", body),
  coverLetter: (body) => post("/api/cover-letter", body),

  runAgent: (body) => post("/api/agent/run", body),
  runs: () => request("/api/agent/runs"),
  run: (id) => request(`/api/agent/runs/${id}`),

  memory: () => request("/api/memory"),
  addMemory: (text, kind) => post("/api/memory", { text, kind }),
  deleteMemory: (id) => request(`/api/memory/${id}`, { method: "DELETE" }),
};
