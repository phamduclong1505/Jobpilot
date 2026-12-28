// Ban sao cua eval/fixtures/resumes: Vercel chi build trong frontend/ nen khong import ra ngoai duoc
import backend from "./python_llm.txt?raw";
import frontend from "./frontend.txt?raw";
import jdBackend from "./jd_backend.txt?raw";
import jdFrontend from "./jd_frontend.txt?raw";

export const DEMO_CVS = [
  { label: "Backend / AI Engineer", text: backend.trim() },
  { label: "Frontend Developer", text: frontend.trim() },
];

// JD hu cau
export const DEMO_JDS = [
  { label: "Python Backend / AI", text: jdBackend.trim() },
  { label: "Frontend React", text: jdFrontend.trim() },
];
