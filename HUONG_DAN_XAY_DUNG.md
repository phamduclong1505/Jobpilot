# Hướng dẫn xây dựng JobPilot từ đầu

Lộ trình dựng lại dự án theo thứ tự phụ thuộc: file nào được import thì viết trước, và mỗi bước có lệnh để chạy kiểm tra. Đây là thứ tự hợp lý suy ra từ cấu trúc code, không phải lịch sử commit thật.

---

## Giai đoạn 0: Khởi tạo repo và môi trường

```powershell
mkdir 9CVProject; cd 9CVProject
git init
mkdir backend\app\rag, backend\app\agent, backend\tests, eval\fixtures\resumes, eval\results, frontend, data, training, serving, .github\workflows
```

1. **`.gitignore`**: thêm `.venv/`, `__pycache__/`, `.env`, `*.db`, `node_modules/`, `dist/`.
2. **`backend/requirements.txt`**: `fastapi`, `uvicorn[standard]`, `openai`, `pydantic`, `numpy`, `pypdf`, `python-multipart`, `sqlmodel`, `python-dotenv`, `httpx`.
3. **`backend/requirements-dev.txt`**: `-r requirements.txt` và `pytest>=8`.
4. **`backend/.env.example`**: các biến `*_MODEL`, `GROQ_API_KEY`, `GEMINI_API_KEY`, `DATABASE_URL=sqlite:///./jobpilot.db`, `CORS_ORIGINS`, `FT_BASE_URL`.
5. Tạo file rỗng `backend/app/__init__.py`, `app/rag/__init__.py`, `app/agent/__init__.py`.

```powershell
cd backend
python -m venv .venv; .venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env      # điền API key
```

---

## Giai đoạn 1: Nền tảng (DB và LLM client)

### Bước 1. `backend/app/db.py`
1. `engine` tạo từ `DATABASE_URL`.
2. Các model `SQLModel`:
   - `Job`: id, source, title, company, location, url, tags, description, seniority, posted.
   - `Chunk`: job_id, section, text, embedding.
   - `EmbeddingCache`: hash văn bản → vector.
   - `MemoryItem`: text, kind, embedding.
   - `AgentRun`: request, answer, trace, usage.
3. `init_db()` gọi `SQLModel.metadata.create_all`. `get_session()` là dependency cho FastAPI.

### Bước 2. `backend/app/llm.py`
1. `MODELS`: registry ánh xạ tên (`groq-gpt-oss`, `gemini-flash`, `jobpilot-ft`) sang base_url, model id và giá. Groq và Gemini đều có endpoint tương thích OpenAI.
2. `default_model(task)` đọc biến `*_MODEL` trong `.env`. `_price()` cho phép ghi đè giá qua env.
3. Theo dõi chi phí:
   - dataclass `Call` và `Usage`.
   - `contextvar` cùng context manager `track_usage()`.
   - `_record()` ghi lại từng lần gọi.
4. `ToolCall`, `Completion` và `_client()`.
5. `complete()` là hàm lõi, có hỗ trợ `tools`. Các hàm khác dựng trên nó:
   - `chat()`.
   - `extract_json()` và `chat_json()`.
   - `StructuredOutputError` và `structured()`: validate bằng Pydantic. Khi sai, gửi lỗi validate lại cho LLM và retry.

### Bước 3. `backend/app/prompts.py`
Các system prompt dùng chung, cùng hàm `match_user()`. `MATCH_SYSTEM` và `match_user()` được dùng cả lúc tạo dữ liệu fine-tune lẫn lúc chạy `/api/match`, nên phải giữ hai bên khớp nhau.

---

## Giai đoạn 2: Thu thập dữ liệu

### Bước 4. `backend/app/job_sources.py`
- Helper: `_clean()` để bỏ HTML, `_job()` để chuẩn hoá dict, `_match()`, `_get()` (httpx).
- Mỗi nguồn một hàm: `remotive()`, `arbeitnow()`, `remoteok()`, `rss()`.

### Bước 5. Dữ liệu fixture: `eval/fixtures/jobs.jsonl`
Gồm khoảng 31 job mẫu, trong đó job `f31` cài sẵn prompt injection để test.

> Lưu ý: `ingest.py` cần chunking, embeddings và retriever, nên viết sau Giai đoạn 3.

---

## Giai đoạn 3: Pipeline RAG tự viết (`app/rag/`)

Viết theo thứ tự từ dưới lên:

| # | File | Nội dung, theo thứ tự |
|---|---|---|
| 6 | `rag/chunking.py` | Regex nhận diện các mục (requirements, benefits…) → `ChunkData` → `_section_of()` → `split_sections()` → `_sentences()` → `chunk_job()` (thêm tiền tố `title @ company \| section`) |
| 7 | `rag/bm25.py` | Từ đồng nghĩa (`k8s→kubernetes`) → `_stem()` → `tokenize()` (giữ `c++`, `node.js`) → class `BM25` (inverted index, idf, `search`) |
| 8 | `rag/fusion.py` | `rrf(rankings, k=60)` |
| 9 | `rag/embeddings.py` | `_normalize()` → `_local_embed()` (hashing offline) → `_remote_embed()` (Gemini, có cache) → `active_backend()` → `embed()` |
| 10 | `rag/vectorstore.py` | `NumpyStore` (brute-force cosine) → `PgVectorStore` (SQL thuần, HNSW) → `_lit()` |
| 11 | `rag/retriever.py` | `RetrievalConfig` → class `Index` (build BM25 và vector, chạy hybrid, RRF, gom chunk thành job, top-k) → `_passes()` (lọc metadata) → `get_index()`, `invalidate()` |
| 12 | `rag/answer.py` | `build_context()` (gắn nhãn `[J#]`, đánh dấu dữ liệu untrusted) → `check_citations()` → `ask()` |

### Bước 13. Hoàn thiện `backend/app/ingest.py`
Thứ tự hàm: `infer_seniority()` → `normalize()` → `upsert()` (lưu Job, chunk, embed, rồi `invalidate()`) → `crawl()` → `load_jsonl()` → `main()` (argparse cho `--jsonl` và `--queries`).

```powershell
python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl
python -m app.ingest --queries python backend "machine learning" react devops data
```

---

## Giai đoạn 4: Match CV với JD

### Bước 14. `backend/app/match.py`
1. `match()` gọi `llm.chat_json()` một lần với `prompts.MATCH_SYSTEM` và `prompts.match_user(resume, jd)`. Đây đúng là định dạng dùng lúc fine-tune (`data/prepare_data.py`), nên model fine-tune nhận được đúng prompt nó đã học.
2. Làm sạch kết quả: kẹp `score` về 0–100; nếu `label` không hợp lệ thì suy ra từ điểm (≥70 Good Fit, ≥45 Potential Fit, còn lại No Fit); trường `reason` được trả ra dưới tên `summary`.

---

## Giai đoạn 5: Agent tự viết (`app/agent/`)

| # | File | Nội dung, theo thứ tự |
|---|---|---|
| 15 | `agent/core.py` | `Tool` (schema Pydantic) → `Budget` → `BudgetExceeded` → `RunContext` (đếm bước, token, $, thời gian, trace) → `AgentResult` → `_assistant_msg()` → **`run_react()`** (vòng lặp ReAct: validate tham số, trả lỗi về cho LLM, loop guard, giới hạn số lần gọi mỗi tool, tổng kết khi hết budget) → `_inline_refs()`, `_safe_json()` |
| 16 | `agent/memory.py` | `all_items()` → `add()` (chống trùng bằng cosine) → `recall()` → `delete()` → `block()` |
| 17 | `agent/reflection.py` | `Scores`, `Critique` → `write_cover_letter()` (writer → critic → revise, dừng khi đạt ngưỡng) |
| 18 | `agent/career.py` | Các model tham số (`SearchArgs`, `JobIdArgs`, `ShortlistArgs`, `RememberArgs`, `RecallArgs`) → `build_tools()` gồm search_jobs, get_job, match_resume, write_cover_letter, shortlist, remember, recall → `run()` |

---

## Giai đoạn 6: API FastAPI

### Bước 19. `backend/app/main.py`
1. `lifespan`: chạy `init_db()` và warm index. Sau đó cấu hình CORS.
2. `guarded()`: bọc `track_usage` và trả kèm `usage`.
3. Viết endpoint theo nhóm:
   - `/api/health`
   - `/api/index/stats` và `/api/index/ingest`
   - `/api/cv/extract-text` (pypdf) và `/api/cv/parse`
   - `/api/search` và `/api/ask`
   - `/api/match` và `/api/cover-letter`
   - `/api/agent/run` và `/api/agent/runs[/{id}]`
   - `/api/memory` (GET, POST, DELETE)

```powershell
uvicorn app.main:app --reload     # http://localhost:8000/docs
```

---

## Giai đoạn 7: Test offline (không cần API key)

### Bước 20. `backend/tests/conftest.py`
`FakeLLM` (LLM giả chạy theo kịch bản), `tool_call()`, các fixture `fake_llm` và `fixture_index`. Đặt `EMBED_OFFLINE=1` và dùng SQLite tạm.

### Bước 21. `tests/test_retrieval.py`
Test tokenize, BM25, RRF, section, prefix, metrics, hybrid, filter.

### Bước 22. `tests/test_agent.py`
Test vòng lặp ReAct, tự sửa tham số, loop guard, budget, retry structured, trích dẫn, match dùng đúng prompt fine-tune, và agent end-to-end.

```powershell
cd ..
pytest -q backend/tests
```

---

## Giai đoạn 8: Eval

1. `eval/metrics.py`: `recall_at_k`, `mrr`, `ndcg_at_k`.
2. `eval/_common.py`: `setup()`, `read_jsonl()`, `write_result()`.
3. Fixture: `queries.jsonl`, `questions.jsonl`, `agent_tasks.jsonl` và `resumes/*.txt`.
4. Các script eval:
   - `run_retrieval.py`
   - `build_dataset.py`
   - `judge.py`, sau đó `run_generation.py`
   - `run_agent.py`

```powershell
python eval/run_retrieval.py --ci
python eval/build_dataset.py          # dữ liệu thật, cần API key
python eval/run_retrieval.py
python eval/run_generation.py
python eval/run_agent.py
```

---

## Giai đoạn 9: Frontend React + Vite

```powershell
cd frontend
npm create vite@latest . -- --template react
npm install
copy .env.example .env               # VITE_API_URL=http://localhost:8000
```

Thứ tự viết:
1. `vite.config.js` và `index.html`.
2. `src/api.js`: hàm `req` chung và object `api`.
3. `src/index.css`.
4. `src/main.jsx`.
5. `src/App.jsx`: `TABS`, `load()` từ localStorage, quản lý state `resume` và `job`.
6. Các page:
   - `CvPage.jsx`: upload và parse CV.
   - `SearchPage.jsx`: `Usage`, `IndexPanel`, `Config`, `Hit`, `renderAnswer`.
   - `MatchPage.jsx`.
   - `AgentPage.jsx`: `MemoryPanel`, `Trace`.
7. `vercel.json` để deploy.

```powershell
npm run dev       # http://localhost:5173
```

---

## Giai đoạn 10: Fine-tune và serving (tuỳ chọn)

1. `data/prepare_data.py`: sinh `train.jsonl` và `test.jsonl`, dùng model teacher để sinh nhãn.
   ```powershell
   pip install datasets
   python data/prepare_data.py --n-train 2000 --n-test 300 --teacher groq-gpt-oss
   ```
2. `training/train_unsloth.py`: chạy QLoRA Qwen2.5-1.5B trên Kaggle hoặc Colab, sau đó đẩy file GGUF lên HF Hub.
3. Thư mục `serving/`: `Dockerfile` và README cho `llama-server`, khai báo model `jobpilot-ft` qua `FT_BASE_URL`.
4. `eval/run_model_compare.py`: so sánh model fine-tune với model API.

---

## Giai đoạn 11: Đóng gói, CI và tài liệu

1. `backend/Dockerfile`: `python:3.11-slim` chạy uvicorn.
2. `.github/workflows/ci.yml`: chạy `pytest` và cổng chặn hồi quy `run_retrieval.py --ci`, rồi upload `eval/results`.
3. `README.md`: kiến trúc, bảng kết quả eval, API.
4. Commit:
```powershell
git add .; git commit -m "Initial commit: JobPilot"
```

---

**Nguyên tắc chung:** đi từ tầng thấp lên tầng cao: `db/llm` → `rag` → `match` → `agent` → `main` → `tests/eval` → `frontend`. Viết xong mỗi tầng thì chạy test hoặc lệnh kiểm tra ngay rồi mới sang tầng tiếp theo.
