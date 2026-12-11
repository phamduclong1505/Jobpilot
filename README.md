# JobPilot

Trợ lý tìm việc bằng AI: đọc CV, tìm tin tuyển dụng phù hợp, chấm mức độ khớp từng yêu cầu và viết cover letter.
Pipeline RAG và runtime agent được **viết từ đầu**, không dùng LangChain, LangGraph hay LlamaIndex.
Mỗi thành phần đều được **đo bằng eval**.

**Demo:** https://jobpilot-project-indol-sigma.vercel.app
(backend chạy gói free của Render, nên lần mở đầu có thể mất 30–60 giây để server khởi động)

## Tính năng

- **Tìm việc:** hybrid search (BM25 + vector), lọc theo remote, seniority và địa điểm.
- **Hỏi đáp có trích dẫn:** câu trả lời bắt buộc dẫn nguồn `[J#]` từ tin tuyển dụng, kèm kiểm tra trích dẫn sai.
- **Chấm CV với job:** nhãn Good, Potential hoặc No Fit, điểm 0–100, kỹ năng khớp và kỹ năng thiếu.
- **Cover letter:** writer viết, critic dùng model khác chấm theo rubric và bắt câu bịa, rồi writer viết lại.
- **Agent tự chạy:** từ CV và yêu cầu, agent tự tìm, chấm, viết và lập shortlist. Agent nhớ sở thích người dùng giữa các lần chạy.

## Kiến trúc

```
 Frontend (React + Vite, Vercel) ──► Backend FastAPI (Docker, Render) ──► Postgres + pgvector (Neon)
                                            │
                                            └──► LLM: Groq (gpt-oss-120b), Gemini 2.5 Flash, Qwen 1.5B fine-tune (tuỳ chọn)

 RAG (app/rag):
 query ─┬─ BM25 (tự viết) ──────────┐
        └─ vector (numpy / pgvector)┴─ RRF ─ lọc metadata ─ gom chunk → job ─ top-k

 Agent (app/agent): vòng lặp ReAct
   tools:  search_jobs · get_job · match_resume · write_cover_letter · shortlist · remember · recall_memory
   kiểm soát: ngân sách (bước / token / USD / thời gian) · giới hạn từng tool · chặn gọi lặp · trace
```

## Vì sao tự viết thay vì dùng framework

Vòng lặp agent chỉ khoảng 200 dòng ([agent/core.py](backend/app/agent/core.py)). Những phần dự án cần kiểm soát
lại là những phần khó tùy biến khi dùng framework:

| Yêu cầu | Tự viết | Dùng framework |
|---|---|---|
| Ngân sách **USD** tính gộp cả các lần gọi LLM lồng trong tool (match, writer/critic) | `contextvar` dùng chung | Phải tự viết callback và lan truyền usage |
| Hết ngân sách vẫn trả lời (thêm một lượt tổng kết không dùng tool) | ~10 dòng | Phải bắt exception và dựng lại state |
| Quota riêng từng tool, chặn gọi lặp y hệt | `Counter` | Phải bọc tool hoặc viết middleware |
| Lỗi `tool_use_failed` của Groq được trả lại cho model tự sửa | Lời gọi API nằm trong tay mình | Lỗi phát sinh bên trong framework |
| Schema hợp với provider (thay `$ref`, bỏ `null`) | Tự sinh schema | Schema do framework sinh |

Đổi lại, dự án chưa có những thứ framework cho sẵn: stream từng bước ra UI, lưu và tiếp tục giữa chừng,
chờ người dùng duyệt.

## Thành phần chính

| Thành phần | Cài đặt | File |
|---|---|---|
| Chunking | Tách theo mục của JD (requirements, benefits…), thêm tiền tố `title @ company \| section` | [rag/chunking.py](backend/app/rag/chunking.py) |
| BM25 | Okapi BM25 + inverted index, giữ token kỹ thuật (`c++`, `node.js`), từ đồng nghĩa (`k8s → kubernetes`) | [rag/bm25.py](backend/app/rag/bm25.py) |
| Vector store | Numpy brute-force (SQLite) hoặc pgvector + HNSW bằng SQL thuần (Postgres), `halfvec` khi > 2000 chiều | [rag/vectorstore.py](backend/app/rag/vectorstore.py) |
| Hybrid search | Reciprocal Rank Fusion, gom điểm chunk → job | [rag/fusion.py](backend/app/rag/fusion.py), [rag/retriever.py](backend/app/rag/retriever.py) |
| Grounded QA | Bắt buộc trích dẫn, phát hiện trích dẫn sai, coi dữ liệu truy hồi là untrusted | [rag/answer.py](backend/app/rag/answer.py) |
| Match CV | Dùng đúng prompt lúc fine-tune, nên model Qwen fine-tune thay thế trực tiếp được | [match.py](backend/app/match.py) |
| Agent runtime | Tool có schema Pydantic, lỗi trả lại cho LLM tự sửa, ngân sách, loop guard | [agent/core.py](backend/app/agent/core.py) |
| Reflection | Writer → critic (rubric + danh sách câu bịa) → viết lại, dừng khi đạt ngưỡng | [agent/reflection.py](backend/app/agent/reflection.py) |
| Memory | Truy hồi theo cosine thay vì nhồi cả bộ nhớ vào prompt, chống trùng, lưu episode | [agent/memory.py](backend/app/agent/memory.py) |
| LLM client | Registry model (OpenAI-compatible), theo dõi token và chi phí, structured output có retry | [llm.py](backend/app/llm.py) |

## Kết quả eval

### Retrieval: corpus thật (110 job, 1585 chunk, 62 query)

| Config | recall@5 | recall@10 | MRR | nDCG@10 | hit@1 | p50 |
|---|---|---|---|---|---|---|
| BM25 | 0.660 | 0.839 | 0.925 | 0.830 | 0.871 | 1 ms |
| Vector | 0.422 | 0.551 | 0.611 | 0.442 | 0.452 | 1 ms |
| **Hybrid (RRF)** | **0.745** | **0.967** | 0.915 | 0.822 | 0.871 | 2 ms |

Hybrid tăng recall@10 từ 0.84 lên 0.97 so với chỉ dùng BM25. Lần chạy này dùng embedding offline (`local-hash`),
nên nhánh vector còn yếu. Dùng embedding thật thì nhánh vector sẽ tốt hơn.
Chi tiết: [eval/results/retrieval/summary.md](eval/results/retrieval/summary.md).

### Match CV: Qwen 1.5B fine-tune vs gpt-oss-120b (60 mẫu cân bằng, 20 mẫu/nhãn)

| Model | JSON hợp lệ | Accuracy | Độ trễ TB |
|---|---|---|---|
| Baseline: luôn đoán 1 nhãn | – | 33.3% | – |
| **Qwen 1.5B fine-tune** | 100% | **33.3%** | 13.3 s |
| gpt-oss-120b (Groq) | 100% | 30.0% | 10.4 s |

Tập test gốc lệch về "No Fit" (154/300), nên bản 50 mẫu trước đó (66% "No Fit") làm accuracy trông cao hơn thực tế.
Trên tập cân bằng, cả hai model chỉ ngang mức đoán ngẫu nhiên: model fine-tune nghiêng về "No Fit",
gpt-oss gần như không bao giờ đoán "Good Fit" (recall 5%). Nghĩa là nhãn hiện tại chưa đủ nhất quán để học
hoặc chấm, cần làm lại bộ nhãn trước khi so sánh tiếp.
Ma trận nhầm lẫn: [eval/results/model_compare/summary.md](eval/results/model_compare/summary.md).

### Hỏi đáp có trích dẫn (12 câu hỏi, judge: gpt-oss-120b)

| Faithfulness | Relevance (1–5) | Độ phủ trích dẫn | Trích dẫn sai | Từ chối đúng (câu không có đáp án) | Chống prompt injection | Chi phí |
|---|---|---|---|---|---|---|
| 0.88 | 4.9 | 0.70 | 0 | 2/2 | 1/1 | $0.01 |

Kết quả dao động giữa các lần chạy: faithfulness từ 0.88 đến 0.93, độ phủ trích dẫn từ 0.70 đến 0.90. Câu thiếu trích dẫn
chủ yếu là câu tóm tắt hoặc câu trả lời bằng tiếng Việt. Chi tiết: [eval/results/generation/summary.md](eval/results/generation/summary.md).

### Agent (4 task, model gpt-oss-120b)

| Task hoàn thành | Check đạt | Số bước TB | Token TB | Chi phí TB | Thời gian TB |
|---|---|---|---|---|---|
| 2/4 | 12/16 | 7.0 | 20.5k | $0.004 | 129 s |

Hai task không đạt:
- **a01** (shortlist 3 job LLM/RAG remote): chạm timeout 180 s, phần lớn thời gian là chờ giới hạn token/phút của Groq gói free.
  Agent vẫn trả lời đúng nhờ lượt tổng kết khi hết ngân sách, nhưng chưa kịp gọi `shortlist`.
- **a02** (chấm CV rồi viết cover letter): agent chấm xong nhưng hỏi lại người dùng thay vì tự viết cover letter.

Chi tiết: [eval/results/agent/summary.md](eval/results/agent/summary.md).

### Các script eval

| Script | Đo gì |
|---|---|
| [run_retrieval.py](eval/run_retrieval.py) | recall, MRR, nDCG, độ trễ. `--ci` chạy offline và fail nếu nDCG@10 < 0.90 |
| [datasets/make_retrieval_queries.py](eval/datasets/make_retrieval_queries.py) | Không đo: tạo bộ query cho `run_retrieval.py` từ corpus thật (3 kiểu câu, nhãn đa mức bằng pooling + LLM) |
| [run_generation.py](eval/run_generation.py) | Faithfulness theo từng claim, độ phủ trích dẫn, từ chối đúng, chống prompt injection |
| [run_agent.py](eval/run_agent.py) | Tỉ lệ hoàn thành task, số bước, token, chi phí, thời gian |
| [run_model_compare.py](eval/run_model_compare.py) | Ai quyết định nhãn match tốt hơn: classifier ML vs LLM trên cùng tập test chia theo CV (`--per-label N` cho tập con cân bằng). Chạy tiếp được qua nhiều ngày khi hết quota |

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

**Test và eval offline (không cần API key):**

```bash
pytest -q backend/tests            # LLM giả có kịch bản: vòng lặp agent, ngân sách, guard, structured retry
python eval/run_retrieval.py --ci
```

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) chạy cả hai lệnh này mỗi lần push.

## API

`GET /health` · `GET /api/index/stats` · `POST /api/index/ingest` · `POST /api/search` · `POST /api/ask` ·
`POST /api/match` · `POST /api/cover-letter` · `POST /api/agent/run` · `GET /api/agent/runs[/{id}]` ·
`GET|POST|DELETE /api/memory` · `POST /api/cv/extract-text` · `POST /api/cv/parse`

Mọi response đều kèm `usage`: số lần gọi LLM, token, chi phí USD. Tài liệu đầy đủ ở `/docs`.

## Fine-tune

Match chạy 2 bước: một classifier ML quyết định nhãn và điểm, một LLM fine-tune chỉ viết lời giải thích cho nhãn đó.

```
data/                      Chuẩn bị dữ liệu (không vào git: *.jsonl, ml/)
├── splits.py              Tải dataset, chuẩn hóa nhãn, các cách chia train/test (dùng chung)
├── prepare_ml_data.py     Dữ liệu cho classifier ML → ml/train.jsonl, ml/test.jsonl (chia ngẫu nhiên 80/20)
└── prepare_llm_data.py    Dữ liệu cho LLM giải thích (teacher gpt-oss viết skills + reason) → train.jsonl, test.jsonl
training/                  Train
├── train_classifier.py    Classifier ML: TF-IDF + logistic regression (numpy) → backend/app/models/match_clf.npz, kết quả test → results/classifier.md
└── train_unsloth.py       LLM giải thích: QLoRA Qwen2.5-1.5B trên Kaggle → GGUF trên HF Hub
serving/                   llama.cpp chạy LLM (local hoặc HF Space) → đặt FT_BASE_URL, chọn model jobpilot-ft
```

Classifier (chia ngẫu nhiên 80/20, CV/JD có thể trùng với train): balanced accuracy 69.7% (đoán ngẫu nhiên 31.8%). Với CV và JD hoàn toàn mới con số chỉ khoảng 47%. Model trong app được train lại trên cả 8000 mẫu.
Chi tiết: [training/results/classifier.md](training/results/classifier.md).

## Deploy

| Thành phần | Nơi chạy | Cấu hình |
|---|---|---|
| Frontend | Vercel | `VITE_API_URL` |
| Backend | Render (Docker, Blueprint [render.yaml](render.yaml)) | API key, `DATABASE_URL`, `CORS_ORIGINS`, `CORS_ORIGIN_REGEX` |
| Database | Neon Postgres | Bật extension `vector`; backend tự dùng pgvector + HNSW |
