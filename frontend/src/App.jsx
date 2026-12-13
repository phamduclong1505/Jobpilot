import { useEffect, useState } from "react";
import CvPage from "./pages/CvPage.jsx";
import SearchPage from "./pages/SearchPage.jsx";
import AskPage from "./pages/AskPage.jsx";
import MatchPage from "./pages/MatchPage.jsx";
import AgentPage from "./pages/AgentPage.jsx";

const TABS = [
  { id: "cv", label: "1. CV" },
  { id: "search", label: "2. Search" },
  { id: "ask", label: "3. Ask (RAG)" },
  { id: "match", label: "4. Match" },
  { id: "agent", label: "5. Agent" },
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
  const [jobForMatch, setJobForMatch] = useState(null);

  useEffect(() => {
    try {
      localStorage.setItem("resume", resume);
    } catch {}
  }, [resume]);

  function openMatch(job) {
    setJobForMatch(job);
    setTab("match");
  }

  return (
    <div className="container">
      <header>
        <h1>JobPilot</h1>
      </header>

      <nav>
        {TABS.map((t) => (
          <button key={t.id} className={tab === t.id ? "active" : ""} onClick={() => setTab(t.id)}>
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "cv" && <CvPage resume={resume} setResume={setResume} />}
      {tab === "search" && <SearchPage onMatch={openMatch} />}
      {tab === "ask" && <AskPage />}
      {tab === "match" && <MatchPage resume={resume} job={jobForMatch} />}
      {tab === "agent" && <AgentPage resume={resume} />}
    </div>
  );
}
