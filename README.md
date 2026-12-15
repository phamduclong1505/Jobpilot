# JobPilot

Trợ lý tìm việc bằng AI: đọc CV, tìm job phù hợp, chấm độ khớp. RAG và agent **tự viết** (không LangChain/LlamaIndex), mọi phần đều có eval.

**Demo:** https://jobpilot-project-indol-sigma.vercel.app (backend Render free, lần đầu chờ 30–60s)

## Tính năng
- **Tìm việc:** hybrid search BM25 + vector, lọc remote / seniority / địa điểm.
- **Hỏi đáp:** bắt buộc trích dẫn `[J#]`, phát hiện trích dẫn sai.
- **Match CV:** Fit / No Fit, điểm 0–100, skill khớp / thiếu.
- **Agent:** tự tìm, chấm, lập shortlist; nhớ sở thích người dùng.

## Kiến trúc
```
React (Vercel) → FastAPI (Render) → Postgres + pgvector (Neon)
LLM: Groq gpt-oss-120b, Gemini 2.5 Flash, Qwen 1.5B fine-tune (tuỳ chọn)
RAG:   BM25 + vector → RRF → lọc metadata → gom chunk thành job
Agent: ReAct, tools search_jobs · get_job · match_resume · shortlist · remember · recall_memory
       ngân sách bước/token/USD/thời gian, giới hạn từng tool, chặn gọi lặp
```
Code: [backend/app/rag/](backend/app/rag/), [agent/core.py](backend/app/agent/core.py), [match.py](backend/app/match.py), [llm.py](backend/app/llm.py).

## Eval ([eval/](eval/README.md))
| | Kết quả |
|---|---|
| Retrieval (110 job, 62 query) | Hybrid recall@10 **0.97** (BM25 0.84) |
| Hỏi đáp (12 câu) | faithfulness 0.88–0.93, 0 trích dẫn sai, chống injection 1/1 |
| Agent (4 task) | 2/4 đạt, ~$0.004/task (lỗi chủ yếu do rate limit Groq free) |

### ML / DL
| Model | Dữ liệu | Kết quả |
|---|---|---|
| Match classifier (Random Forest, 500 cây, 8 features) | val 1.290 cặp CV–JD, chia theo CV | balanced acc **66.7%**, macro-F1 0.666, AUC 0.716; recall No Fit 0.70 / Fit 0.64 |
| Qwen2.5-1.5B + LoRA (viết giải thích) | train 828, val 98 | eval loss 1.36 → **0.74**, perplexity 3.89 → **2.10** (so với base) |

Test set của classifier chưa đo (để dành 1 lần khi chốt model). Số liệu: [meta.json](backend/models/match/meta.json), [metrics.json](llm/metrics.json).

## Chạy local
```bash
cd backend && python -m venv .venv && .venv\Scripts\activate
pip install -r requirements-dev.txt && copy .env.example .env   # điền GROQ_API_KEY, GEMINI_API_KEY
python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl
uvicorn app.main:app --reload                                   # http://localhost:8000/docs
cd frontend && npm install && npm run dev                       # http://localhost:5173
```
Test offline (chạy trong CI, gồm cả gate chất lượng truy hồi): `pytest -q backend/tests`.

## ML / Fine-tune
- [ml/](ml/HUONG_DAN.md): classifier offline ra nhãn Fit/No Fit + điểm.
- [llm/](llm/HUONG_DAN.md): Qwen 1.5B fine-tune viết giải thích cho nhãn.

## Deploy
Frontend: Vercel (`VITE_API_URL`). Backend: Render ([render.yaml](render.yaml)). DB: Neon, bật extension `vector`.
