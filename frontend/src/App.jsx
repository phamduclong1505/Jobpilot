import { useEffect, useState } from "react";
import { api } from "./api";
import CvPage from "./pages/CvPage.jsx";
import SearchPage from "./pages/SearchPage.jsx";
import MatchPage from "./pages/MatchPage.jsx";
import AgentPage from "./pages/AgentPage.jsx";

const TABS = [
  { id: "cv", label: "1. CV" },
  { id: "search", label: "2. Search & Ask (RAG)" },
  { id: "match", label: "3. Match" },
  { id: "agent", label: "4. Agent" },
];

function load(key, fallback) {
  try {
    return localStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
}

export default function App() {
  const [tab, setTab] = useState("search");
  const [resume, setResume] = useState(load("resume", ""));
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("");
  const [jobForMatch, setJobForMatch] = useState(null);

  useEffect(() => {
    try {
      localStorage.setItem("resume", resume);
    } catch {}
  }, [resume]);

  useEffect(() => {
    api
      .models()
      .then((d) => {
        setModels(d.models);
        setModel(d.defaults.agent);
      })
      .catch(() => setModels([]));
  }, []);

  function openMatch(job) {
    setJobForMatch(job);
    setTab("match");
  }

  return (
    <div className="container">
      <header>
        <h1>JobPilot</h1>
        <label>
          Model:{" "}
          <select value={model} onChange={(e) => setModel(e.target.value)}>
            {models.map((m) => (
              <option key={m}>{m}</option>
            ))}
          </select>
        </label>
      </header>

      <nav>
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "cv" && <CvPage resume={resume} setResume={setResume} model={model} />}
      {tab === "search" && <SearchPage model={model} onMatch={openMatch} />}
      {tab === "match" && <MatchPage resume={resume} model={model} job={jobForMatch} />}
      {tab === "agent" && <AgentPage resume={resume} model={model} />}
    </div>
  );
}
