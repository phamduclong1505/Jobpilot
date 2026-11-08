# JobPilot – AI agent hỗ trợ ứng tuyển, dùng model fine-tune có thể hoán đổi

Upload CV → agent parse CV, chấm độ phù hợp với JD, viết cover letter, theo dõi đơn ứng tuyển.
Mọi model (Qwen 1.5B tự fine-tune, Groq, Gemini) đi qua **một client tương thích OpenAI**:
đổi model chỉ cần đổi cấu hình (`backend/app/llm.py`, `.env`) hoặc chọn trong dropdown trên giao diện.

```
React (Vercel) ──► FastAPI (Render) ──► llm.py registry ─┬─► llama.cpp + GGUF fine-tune (HF Space)
                        │                                 ├─► Groq API
                        └─► SQLite / Postgres (Supabase)  └─► Gemini API
```

## Kết quả eval

_(chạy `eval/run_eval.py` rồi dán bảng từ `eval/results.md` vào đây)_

## Chạy local

**Backend**
```bash
cd backend
python -m venv .venv && .venv\Scripts\activate      # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                                # điền GROQ_API_KEY (miễn phí tại console.groq.com)
uvicorn app.main:app --reload                         # http://localhost:8000/docs
```

**Frontend** (cần Node 18+)
```bash
cd frontend
npm install
npm run dev                                           # http://localhost:5173
```

## Pipeline fine-tune

1. **Dữ liệu:** `python data/prepare_data.py --teacher groq-llama` tạo `data/train.jsonl` và `data/test.jsonl` từ dataset
   [`cnamuangtoun/resume-job-description-fit`](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit).
   Nhãn lấy từ dataset gốc; model teacher chỉ sinh phần score, skills và lý do. Nhớ kiểm tra license của dataset
   và điều khoản dùng output của nhà cung cấp làm dữ liệu train.
2. **Train:** chạy `training/train_unsloth.py` trên Kaggle (GPU T4 miễn phí), QLoRA trên Qwen2.5-1.5B-Instruct,
   rồi push adapter LoRA và file GGUF lên Hugging Face Hub.
3. **Serve:** tạo một HF Space loại Docker từ thư mục `serving/` (sửa `HF_REPO` trong Dockerfile).
4. **Kết nối:** trong `.env` của backend, đặt `FT_BASE_URL=https://<user>-<space>.hf.space/v1`
   và `MATCH_MODEL=jobpilot-ft`.
5. **Eval:** `python eval/run_eval.py --models jobpilot-ft groq-llama --limit 300`

## Deploy miễn phí

| Thành phần | Nơi deploy | Ghi chú |
|---|---|---|
| Frontend | Vercel / Netlify | Root dir `frontend`, biến môi trường `VITE_API_URL` |
| Backend | Render (Docker, free) | Root dir `backend`; đặt API key, `CORS_ORIGINS`, `DATABASE_URL` |
| Database | Supabase / Neon Postgres | Thêm `psycopg2-binary` vào requirements khi dùng Postgres |
| Model | Hugging Face Space (CPU free) | Ngủ khi không ai dùng, request đầu tiên sẽ chậm |

## API

`GET /api/models` · `POST /api/cv/extract-text` · `POST /api/cv/parse` · `POST /api/match` ·
`POST /api/cover-letter` · `GET|POST /api/applications` · `PATCH|DELETE /api/applications/{id}`

## Tính năng Agent / RAG

| Tính năng | Backend | API |
|---|---|---|
| **Agent tìm việc** — vòng lặp tool calling: `search_jobs` (Remotive, RemoteOK, Arbeitnow), `fetch_rss` (We Work Remotely hoặc RSS bất kỳ), `rank_jobs` (embedding), `shortlist`, `remember` | `app/agent.py`, `app/jobs_agent.py`, `app/job_sources.py` | `POST /api/agent/jobs` |
| **Kanban** — CRUD đầy đủ, kéo thả, ghi chú/liên hệ/JD/ngày follow-up | `app/main.py` | `/api/applications` |
| **Agent follow-up** — quét pipeline, tạo nhắc việc + email nháp; chạy tay hoặc **cron** (APScheduler, `FOLLOWUP_CRON`, giờ UTC) | `app/followup.py` | `POST /api/agent/followup`, `/api/reminders`, `/api/agent/runs` |
| **Memory** — bộ nhớ dài hạn dùng chung cho các agent (agent tự ghi qua tool `remember`, người dùng CRUD) | `app/memory.py` | `/api/memory` |
| **Phỏng vấn mô phỏng** — lập câu hỏi theo JD, chấm từng câu (0-10) dựa trên toàn bộ hội thoại, tối đa 1 câu hỏi vặn/câu, tổng kết cuối buổi | `app/interview.py` | `/api/interview/*` |
| **Match CV–JD bằng RAG** — chia chunk CV/JD → embedding → mỗi yêu cầu JD truy hồi đoạn CV gần nghĩa nhất → đưa bằng chứng vào LLM; điểm = 70% LLM + 30% ngữ nghĩa | `app/embeddings.py`, `app/rag.py` | `POST /api/match` (`rag: false` để dùng cách cũ) |

Embedding mặc định dùng Gemini (`gemini-embedding-001`, cần `GEMINI_API_KEY`), có cache trong DB.
Không có key → tự fallback sang hashing embedding offline (chạy được nhưng kém ngữ nghĩa hơn).
Agent cần model hỗ trợ tool calling (mặc định `groq-llama`, cấu hình `AGENT_MODEL`).
