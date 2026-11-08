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

const send = (method, path, body) =>
  request(path, {
    method,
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
  updateApp: (id, changes) => send("PATCH", `/api/applications/${id}`, changes),
  deleteApp: (id) => request(`/api/applications/${id}`, { method: "DELETE" }),

  // Agent tim viec + follow-up
  searchJobs: (resume, request, model) => post("/api/agent/jobs", { resume, request, model }),
  runFollowup: (model) => post("/api/agent/followup", { model }),
  agentRuns: () => request("/api/agent/runs"),
  schedule: () => request("/api/agent/schedule"),
  reminders: () => request("/api/reminders"),
  updateReminder: (id, changes) => send("PATCH", `/api/reminders/${id}`, changes),
  deleteReminder: (id) => request(`/api/reminders/${id}`, { method: "DELETE" }),

  // Memory
  memory: () => request("/api/memory"),
  putMemory: (key, value) => send("PUT", "/api/memory", { key, value }),
  deleteMemory: (id) => request(`/api/memory/${id}`, { method: "DELETE" }),

  // Phong van mo phong
  startInterview: (body) => post("/api/interview/start", body),
  answerInterview: (id, answer) => post(`/api/interview/${id}/answer`, { answer }),
  finishInterview: (id) => post(`/api/interview/${id}/finish`, {}),
  interviews: () => request("/api/interview"),
  getInterview: (id) => request(`/api/interview/${id}`),
};
