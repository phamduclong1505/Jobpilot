import { useEffect, useState } from "react";
import { Icon } from "./components/ui.jsx";
import CvPage from "./pages/CvPage.jsx";
import SearchPage from "./pages/SearchPage.jsx";
import AskPage from "./pages/AskPage.jsx";
import MatchPage from "./pages/MatchPage.jsx";
import AgentPage from "./pages/AgentPage.jsx";

const TABS = [
  { id: "search", label: "Tìm việc" },
  { id: "match", label: "Chấm CV" },
  { id: "ask", label: "Hỏi đáp" },
  { id: "agent", label: "Trợ lý" },
  { id: "cv", label: "CV của tôi" },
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
  const [resume, setResume] = useState(() => load("resume", ""));
  const [jobForMatch, setJobForMatch] = useState(null);

  useEffect(() => {
    try {
      localStorage.setItem("resume", resume);
    } catch {}
  }, [resume]);

  function open(id) {
    setTab(id);
    window.scrollTo(0, 0);
  }

  function openMatch(job) {
    setJobForMatch({ ...job }); // object moi: chon lai cung mot job van cap nhat MatchPage
    open("match");
  }

  const openCv = () => open("cv");
  const pages = {
    search: <SearchPage onMatch={openMatch} />,
    match: <MatchPage resume={resume} job={jobForMatch} onOpenCv={openCv} />,
    ask: <AskPage />,
    agent: <AgentPage resume={resume} onOpenCv={openCv} />,
    cv: <CvPage resume={resume} setResume={setResume} />,
  };

  return (
    <>
      <header className="topbar">
        <div className="topbar-in">
          <span className="brand"><Icon name="agent" size={22} /> JobPilot</span>
          <nav aria-label="Chức năng chính">
            {TABS.map((t) => (
              <button key={t.id} aria-current={tab === t.id ? "page" : undefined} onClick={() => open(t.id)}>
                <span className="nav-icon">
                  <Icon name={t.id} />
                  {t.id === "cv" && !resume.trim() && <i className="dot" role="img" aria-label="Chưa có CV" title="Chưa có CV" />}
                </span>
                {t.label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      {/* Giu moi trang trong DOM de khong mat ket qua khi chuyen tab */}
      <main>
        {TABS.map((t) => (
          <section key={t.id} hidden={tab !== t.id}>{pages[t.id]}</section>
        ))}
      </main>
    </>
  );
}
