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
