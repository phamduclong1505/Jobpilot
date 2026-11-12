# JobPilot: RAG + Agent tự viết, không dùng framework, đo bằng số liệu

Trợ lý tìm việc chạy trên corpus tin tuyển dụng thật. Toàn bộ pipeline RAG và runtime agent được
**viết từ đầu** (không LangChain/LangGraph/LlamaIndex), và mọi thành phần đều có **eval + ablation**.

```
                 ┌──────────── RAG (app/rag) ─────────────┐
 query ─ rewrite/multi-query/HyDE ─┬─ BM25 (tự viết) ─┐   │
                                   └─ vector (numpy / ├─ RRF ─ lọc metadata ─ gom chunk→job ─ rerank ─ top-k
                                       pgvector HNSW) ┘   │                          (cross-encoder / LLM)
                 └────────────────────────────────────────┘
                                   ▲
 Agent (app/agent): ReAct | Plan-and-Execute ── tools: search_jobs · get_job · match_resume ·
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
| **Reranking** | Cross-encoder `bge-reranker-base` (local) hoặc LLM listwise | [rag/rerank.py](backend/app/rag/rerank.py) |
| **Query transformation** | Rewrite + trích bộ lọc (structured), multi-query, HyDE | [rag/query.py](backend/app/rag/query.py) |
| **Grounded QA** | Trích dẫn `[J#]` bắt buộc, kiểm tra trích dẫn sai và câu không có trích dẫn, dữ liệu truy hồi coi là untrusted | [rag/answer.py](backend/app/rag/answer.py) |
| **RAG ngược cho match CV** | Mỗi yêu cầu JD được đối chiếu với bằng chứng truy hồi từ CV (hybrid). LLM phán `met/partial/missing` và phải trích `[E#]`. Guard: kết luận `met` mà không có bằng chứng thì bị hạ xuống `partial`. Điểm tính tất định | [match.py](backend/app/match.py) |
| **Agent runtime** | Tool có schema Pydantic + validate, lỗi tool trả lại cho LLM tự sửa, budget (bước/token/$/timeout), loop guard, giới hạn số lần gọi mỗi tool, tổng kết an toàn khi hết budget | [agent/core.py](backend/app/agent/core.py) |
| **Plan-and-Execute** | Planner (structured), executor ReAct ngắn cho từng bước, replan khi một bước thất bại, synthesizer tổng hợp | [agent/planner.py](backend/app/agent/planner.py) |
| **Reflection** | Writer → critic (rubric có cấu trúc + danh sách claim bịa) → revise, dừng khi đạt ngưỡng | [agent/reflection.py](backend/app/agent/reflection.py) |
| **Memory** | Bộ nhớ dài hạn truy hồi theo cosine (không nhồi cả bộ nhớ vào prompt), chống trùng, lưu episode sau mỗi lần chạy | [agent/memory.py](backend/app/agent/memory.py) |
| **LLM client** | Registry model, theo dõi token/chi phí qua contextvar, structured output có retry kèm thông báo lỗi validate | [llm.py](backend/app/llm.py) |

## Eval

| Script | Đo gì |
|---|---|
| [run_retrieval.py](eval/run_retrieval.py) | Ablation: recall@5/10, MRR, nDCG@10, hit@1, p50/p95 latency, chi phí cho từng cấu hình (bm25 · vector · hybrid · +rerank · +HyDE · +rewrite · +multi-query). Có `--gate` để chặn regression trong CI |
| [build_dataset.py](eval/build_dataset.py) | Sinh query eval trên corpus thật theo 3 kiểu (keyword / câu tự nhiên / diễn đạt lại), gán nhãn đa mức bằng pooling + LLM, đánh dấu `verified=false` để duyệt tay |
| [run_generation.py](eval/run_generation.py) | Faithfulness (tách claim, judge từng claim), relevance, độ phủ trích dẫn, tỉ lệ từ chối đúng với câu hỏi không có đáp án, **khả năng chống prompt injection** (job `f31` cài lệnh độc) |
| [calibrate_judge.py](eval/calibrate_judge.py) | Judge có đáng tin không: accuracy, Cohen's κ, recall khi bắt câu trả lời không trung thực, so với nhãn người |
| [run_agent.py](eval/run_agent.py) | ReAct so với Plan-and-Execute: tỉ lệ hoàn thành task (check tất định), số bước, token, chi phí, thời gian |
| [run_model_compare.py](eval/run_model_compare.py) | Model fine-tune Qwen 1.5B so với model API trên tác vụ match |

### Kết quả retrieval: fixture (31 job, 30 query gán nhãn đa mức), embedding offline (chạy trong CI)

| Config | recall@5 | recall@10 | MRR | nDCG@10 | hit@1 |
|---|---|---|---|---|---|
| bm25 | 0.933 | 0.967 | 0.967 | 0.942 | 0.933 |
| vector (hashing) | 0.894 | 0.928 | 0.874 | 0.844 | 0.800 |
| **hybrid (RRF)** | **0.950** | **0.983** | **0.967** | **0.950** | **0.933** |

> Fixture nhỏ và nhiều từ khóa nên BM25 đã rất mạnh. Con số có ý nghĩa nằm ở corpus thật:
> `python -m app.ingest --queries ...` → `eval/build_dataset.py` → `eval/run_retrieval.py --corpus main --queries eval/data/retrieval_synth.jsonl --configs all`.
> Các bảng đầy đủ được ghi vào `eval/results/*.md`.

## Chạy local

```bash
cd backend
python -m venv .venv && .venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements-dev.txt                    # + requirements-rerank.txt nếu muốn dùng cross-encoder
copy .env.example .env                                  # điền GROQ_API_KEY, GEMINI_API_KEY
python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl                           # corpus mẫu
python -m app.ingest --queries python backend "machine learning" react devops data  # crawl corpus thật
uvicorn app.main:app --reload                           # http://localhost:8000/docs
```
Frontend: `cd frontend && npm install && npm run dev` → http://localhost:5173

**Test + eval offline (không cần API key):**
```bash
pytest -q backend/tests                                  # LLM giả có kịch bản: agent loop, budget, guard, structured retry...
python eval/run_retrieval.py --offline --gate "hybrid:ndcg@10>=0.90"
```

## API

`GET /api/index/stats` · `POST /api/index/ingest` · `POST /api/search` · `POST /api/ask` ·
`POST /api/match` · `POST /api/cover-letter` · `POST /api/agent/run` · `GET /api/agent/runs[/{id}]` ·
`GET|POST|DELETE /api/memory` · `POST /api/cv/extract-text` · `POST /api/cv/parse`

`/api/search` và `/api/ask` nhận `config` = `{mode, rerank, rewrite, multi_query, hyde, k, filters}`. Đây cũng là
các cấu hình được dùng trong ablation. Mọi response đều kèm `usage` (số lần gọi LLM, token, chi phí USD).

## Fine-tune (phụ)

`data/prepare_data.py` → `training/train_unsloth.py` (QLoRA Qwen2.5-1.5B trên Kaggle) → `serving/` (llama.cpp
trên HF Space) → đặt `FT_BASE_URL` và chọn model `jobpilot-ft`. So sánh bằng `eval/run_model_compare.py`.

## Deploy

| Thành phần | Nơi deploy | Ghi chú |
|---|---|---|
| Frontend | Vercel / Netlify | `VITE_API_URL` |
| Backend | Render (Docker) | API key, `CORS_ORIGINS`, `DATABASE_URL` |
| DB + vector | Supabase / Neon Postgres | bật extension `vector`, thêm `psycopg2-binary`; tự dùng `PgVectorStore` (HNSW) |
