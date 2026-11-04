const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(BASE + path, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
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
  extractText: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/api/cv/extract-text", { method: "POST", body: form });
  },
  parseCv: (resume, model) => post("/api/cv/parse", { resume, model }),
  match: (resume, jd, model) => post("/api/match", { resume, jd, model }),
  coverLetter: (resume, jd, model) => post("/api/cover-letter", { resume, jd, model }),
  listApps: () => request("/api/applications"),
  createApp: (body) => post("/api/applications", body),
  updateApp: (id, status) =>
    request(`/api/applications/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ status }),
    }),
  deleteApp: (id) => request(`/api/applications/${id}`, { method: "DELETE" }),
};
