const BASE = import.meta.env.VITE_API_URL || "http://localhost:8000";

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(BASE + path, options);
  } catch {
    throw new Error("Không kết nối được máy chủ. Hãy thử lại sau.");
  }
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
  extractText: (file) => {
    const form = new FormData();
    form.append("file", file);
    return request("/api/cv/extract-text", { method: "POST", body: form });
  },

  search: (query, config) => post("/api/search", { query, config }),
  ask: (query, config) => post("/api/ask", { query, config }),

  match: (body) => post("/api/match", body),

  runAgent: (body) => post("/api/agent/run", body),
};
