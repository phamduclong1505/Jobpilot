# JobPilot: RAG + Agent tự viết, không dùng framework, đo bằng số liệu

Trợ lý tìm việc chạy trên corpus tin tuyển dụng thật. Toàn bộ pipeline RAG và runtime agent được
**viết từ đầu** (không LangChain/LangGraph/LlamaIndex), và mọi thành phần đều có **eval + ablation**.

```
 RAG (app/rag):
 query ─┬─ BM25 (tự viết) ─┐
        └─ vector (numpy / ├─ RRF ─ lọc metadata ─ gom chunk→job ─ top-k
            pgvector HNSW) ┘
                                   ▲
 Agent (app/agent): ReAct ────────────────────── tools: search_jobs · get_job · match_resume ·
   budget (bước/token/$/thời gian) · trace        write_cover_letter (reflection) · shortlist · remember/recall
   loop guard · giới hạn quyền tool              memory dài hạn có truy hồi ngữ nghĩa (preference/fact/episode)
```

## Chủ đề đi sâu

| Chủ đề | Cài đặt | File |
|---|---|---|
| **Chunking có cấu trúc + contextual** | Nhận diện mục của JD (requirements/benefits…), thêm tiền tố `title @ company \| section` vào chunk trước khi index | [rag/chunking.py](backend/app/rag/chunking.py) |
| **BM25 tự viết** | Okapi BM25 + inverted index, tokenizer giữ token kỹ thuật (`c++`, `node.js`), từ đồng nghĩa (`k8s→kubernetes`) | [rag/bm25.py](backend/app/rag/bm25.py) |
| **Vector store** | Numpy brute-force (SQLite) / **pgvector + HNSW bằng SQL thuần** (Postgres) | [rag/vectorstore.py](backend/app/rag/vectorstore.py) |
| **Hybrid search** | Reciprocal Rank Fusion, gom điểm chunk→job | [rag/fusion.py](backend/app/rag/fusion.py), [rag/retriever.py](backend/app/rag/retriever.py) |
| **Grounded QA** | Trích dẫn `[J#]` bắt buộc, kiểm tra trích dẫn sai và câu không có trích dẫn, dữ liệu truy hồi coi là untrusted | [rag/answer.py](backend/app/rag/answer.py) |
| **Match CV dùng prompt fine-tune** | Một lần gọi LLM với đúng prompt lúc fine-tune (`MATCH_SYSTEM` / `match_user`), nên model Qwen fine-tune dùng được trực tiếp. Trả về label, điểm 0–100, kỹ năng khớp/thiếu, lý do; kết quả sai định dạng được làm sạch | [match.py](backend/app/match.py) |
| **Agent runtime** | Tool có schema Pydantic + validate, lỗi tool trả lại cho LLM tự sửa, budget (bước/token/$/timeout), loop guard, giới hạn số lần gọi mỗi tool, tổng kết an toàn khi hết budget | [agent/core.py](backend/app/agent/core.py) |
| **Reflection** | Writer → critic (rubric có cấu trúc + danh sách claim bịa) → revise, dừng khi đạt ngưỡng | [agent/reflection.py](backend/app/agent/reflection.py) |
| **Memory** | Bộ nhớ dài hạn truy hồi theo cosine (không nhồi cả bộ nhớ vào prompt), chống trùng, lưu episode sau mỗi lần chạy | [agent/memory.py](backend/app/agent/memory.py) |
| **LLM client** | Registry model, theo dõi token/chi phí qua contextvar, structured output có retry kèm thông báo lỗi validate | [llm.py](backend/app/llm.py) |

## Eval

| Script | Đo gì |
|---|---|
| [run_retrieval.py](eval/run_retrieval.py) | recall@10, MRR, nDCG@10, độ trễ trung vị cho pipeline hybrid. Mặc định chạy trên dữ liệu thật; `--ci` chạy trên fixtures offline và fail nếu nDCG@10 < 0.90 hoặc recall@10 < 0.95 |
| [build_dataset.py](eval/build_dataset.py) | Sinh query eval trên corpus thật theo 3 kiểu (keyword / câu tự nhiên / diễn đạt lại), gán nhãn đa mức bằng pooling + LLM, đánh dấu `verified=false` để duyệt tay |
| [run_generation.py](eval/run_generation.py) | Faithfulness (tách claim, judge từng claim), relevance, độ phủ trích dẫn, tỉ lệ từ chối đúng với câu hỏi không có đáp án, **khả năng chống prompt injection** (job `f31` cài lệnh độc) |
| [run_agent.py](eval/run_agent.py) | Agent ReAct: tỉ lệ hoàn thành task (check tất định), số bước, token, chi phí, thời gian |
| [run_model_compare.py](eval/run_model_compare.py) | Model fine-tune Qwen 1.5B so với model API trên tác vụ match |

### Kết quả retrieval: fixture (31 job, 30 query gán nhãn đa mức), embedding offline (chạy trong CI)

| Config | recall@5 | recall@10 | MRR | nDCG@10 | hit@1 |
|---|---|---|---|---|---|
| bm25 | 0.933 | 0.967 | 0.967 | 0.942 | 0.933 |
| vector (hashing) | 0.894 | 0.928 | 0.874 | 0.844 | 0.800 |
| **hybrid (RRF)** | **0.950** | **0.983** | **0.967** | **0.950** | **0.933** |

> Fixture nhỏ và nhiều từ khóa nên BM25 đã rất mạnh. Con số có ý nghĩa nằm ở corpus thật:
> `python -m app.ingest --queries ...` → `eval/build_dataset.py` → `eval/run_retrieval.py`.
> Các bảng đầy đủ được ghi vào `eval/results/*.md`.

## Chạy local

```bash
cd backend
python -m venv .venv && .venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt
copy .env.example .env                                  # điền GROQ_API_KEY, GEMINI_API_KEY
python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl                           # corpus mẫu
python -m app.ingest --queries python backend "machine learning" react devops data  # crawl corpus thật
uvicorn app.main:app --reload                           # http://localhost:8000/docs
```
Frontend: `cd frontend && npm install && npm run dev` → http://localhost:5173

**Test + eval offline (không cần API key):**
```bash
pytest -q backend/tests                                  # LLM giả có kịch bản: agent loop, budget, guard, structured retry...
python eval/run_retrieval.py --ci
```

## API

`GET /api/index/stats` · `POST /api/index/ingest` · `POST /api/search` · `POST /api/ask` ·
`POST /api/match` · `POST /api/cover-letter` · `POST /api/agent/run` · `GET /api/agent/runs[/{id}]` ·
`GET|POST|DELETE /api/memory` · `POST /api/cv/extract-text` · `POST /api/cv/parse`

`/api/search` và `/api/ask` nhận `config` = `{k, filters}` (pipeline cố định: hybrid BM25 + vector + RRF). Mọi response đều kèm `usage` (số lần gọi LLM, token, chi phí USD).

## Fine-tune (phụ)

`data/prepare_data.py` → `training/train_unsloth.py` (QLoRA Qwen2.5-1.5B trên Kaggle) → `serving/` (llama.cpp
trên HF Space) → đặt `FT_BASE_URL` và chọn model `jobpilot-ft`. So sánh bằng `eval/run_model_compare.py`.

## Deploy

| Thành phần | Nơi deploy | Ghi chú |
|---|---|---|
| Frontend | Vercel / Netlify | `VITE_API_URL` |
| Backend | Render (Docker) | API key, `CORS_ORIGINS`, `DATABASE_URL` |
| DB + vector | Supabase / Neon Postgres | bật extension `vector`, thêm `psycopg2-binary`; tự dùng `PgVectorStore` (HNSW) |
