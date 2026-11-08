import { useEffect, useState } from "react";
import { api } from "./api";
import CvPage from "./pages/CvPage.jsx";
import MatchPage from "./pages/MatchPage.jsx";
import ApplicationsPage from "./pages/ApplicationsPage.jsx";
import JobsPage from "./pages/JobsPage.jsx";
import InterviewPage from "./pages/InterviewPage.jsx";

const TABS = [
  { id: "cv", label: "1. CV" },
  { id: "match", label: "2. Match JD" },
  { id: "jobs", label: "3. Tìm việc (Agent)" },
  { id: "apps", label: "4. Applications" },
  { id: "interview", label: "5. Phỏng vấn thử" },
];

export default function App() {
  const [tab, setTab] = useState("cv");
  // CV duoc luu trong localStorage de tai lai trang khong mat
  const [resume, setResume] = useState(localStorage.getItem("resume") || "");
  const [models, setModels] = useState([]);
  const [model, setModel] = useState("");

  useEffect(() => {
    localStorage.setItem("resume", resume);
  }, [resume]);

  useEffect(() => {
    api
      .models()
      .then((d) => {
        setModels(d.models);
        setModel(d.defaults.match);
      })
      .catch(() => setModels([]));
  }, []);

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
          <button
            key={t.id}
            className={tab === t.id ? "active" : ""}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </nav>

      {tab === "cv" && <CvPage resume={resume} setResume={setResume} model={model} />}
      {tab === "match" && <MatchPage resume={resume} model={model} />}
      {tab === "jobs" && <JobsPage resume={resume} model={model} />}
      {tab === "apps" && <ApplicationsPage model={model} />}
      {tab === "interview" && <InterviewPage resume={resume} model={model} />}
    </div>
  );
}
