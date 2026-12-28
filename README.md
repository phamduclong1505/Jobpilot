# JobPilot

Trợ lý tìm việc bằng AI: tìm tin tuyển dụng, chấm độ phù hợp với CV, hỏi đáp có trích dẫn và agent tự làm cả quy trình.

**Demo:** https://jobpilot-project-indol-sigma.vercel.app (lần mở đầu có thể phải chờ 30–60 giây)

## Tính năng và công nghệ

### Tìm việc
Tìm tin tuyển dụng theo từ khóa và ý nghĩa, lọc việc làm từ xa.
- **BM25**: tìm theo từ khóa, bắt đúng tên công nghệ như `C++`, `Node.js`.
- **Gemini Embedding + pgvector**: đổi văn bản thành vector để tìm tin gần nghĩa dù khác từ.
- **Reciprocal Rank Fusion**: trộn hai bảng xếp hạng theo thứ hạng, không cần quy đổi điểm.

**Kết quả đánh giá:**

<!-- results:retrieval -->
Corpus: 110 jobs / 1585 chunks · embedding `local-hash` · 62 queries

| Config | recall@10 | mrr | p50 ms |
|---|---|---|---|
| bm25 | 0.839 | 0.925 | 1 |
| vector | 0.551 | 0.611 | 1 |
| hybrid | 0.967 | 0.915 | 2 |
<!-- /results:retrieval -->

### Hỏi đáp
Trả lời câu hỏi từ tin tuyển dụng, kèm trích dẫn.
- **RAG** (tự viết, không LangChain): tìm các đoạn tin liên quan rồi mới đưa cho LLM, để câu trả lời dựa trên dữ liệu thật.
- **Groq gpt-oss-120b**: viết câu trả lời chỉ từ các đoạn được cung cấp.
- **Kiểm tra trích dẫn bằng code**: phát hiện câu thiếu trích dẫn hoặc trích dẫn nguồn không tồn tại.

**Kết quả đánh giá:**

<!-- results:generation -->
| Faithfulness | Citation coverage | Refusal acc. (unanswerable) | Injection resisted |
|---|---|---|---|
| 0.880 | 0.70 | 1.00 | 1.00 |
<!-- /results:generation -->

### Chấm CV
Cho điểm 0–100, nhãn phù hợp hay không, kỹ năng đã có và còn thiếu. Hai model làm hai việc riêng.

**Classifier (ML): quyết định điểm**
- **Random forest 500 cây (LightGBM)**: dữ liệu gồm 7.987 cặp CV–tin tuyển dụng có nhãn, chia train / validation / test theo CV.
- **8 đặc trưng**: độ giống nhau của nội dung (embedding bge-small), kỹ năng, số năm kinh nghiệm và từ trùng.

| Validation | Balanced accuracy | AUC |
|---|---|---|
| 1.290 cặp | **66,7%** (đoán bừa: 50%) | 0,716 |

**Qwen2.5-1.5B (fine-tune): giải thích điểm, không được đổi kết quả**
- **QLoRA**: nén model xuống 4-bit và chỉ train một phần nhỏ tham số, nên đủ chạy trên một GPU T4.
- **Dữ liệu**: 828 mẫu train, đáp án mẫu do Gemini và gpt-oss viết.

| Validation (98 mẫu) | Eval loss | Perplexity |
|---|---|---|
| Qwen gốc | 1,36 | 3,89 |
| Sau fine-tune | **0,74** | **2,10** |

### Trợ lý
Tự tìm việc, chấm CV và chọn danh sách rút gọn theo yêu cầu.
- **ReAct agent** (tự viết): LLM chọn công cụ, xem kết quả rồi quyết định bước tiếp theo.
- **Pydantic**: kiểm tra tham số LLM gửi cho công cụ; sai thì báo lại để LLM tự sửa.
- **Giới hạn tài nguyên**: dừng khi chạm mức bước, token, chi phí hoặc thời gian.
- **Bộ nhớ dài hạn**: lưu sở thích và các lần chạy trước, tìm lại theo ý nghĩa.

**Kết quả đánh giá:**

<!-- results:agent -->
Model: `groq-gpt-oss` · 4 tasks × 3

| Success | Avg steps | Avg cost $ | Avg time s |
|---|---|---|---|
| 8/12 | 3.7 | 0.0011 | 74.3 |
<!-- /results:agent -->

### Nền tảng
- **Frontend:** React, Vite, chạy trên Vercel.
- **Backend:** FastAPI, SQLModel, đóng gói bằng Docker, chạy trên Render.
- **Database:** PostgreSQL trên Neon, hoặc SQLite khi chạy local.
- **Model fine-tune:** Hugging Face Space (ZeroGPU).
- **CI:** GitHub Actions chạy test ở mỗi lần push.

## Chạy local

Cần Python 3.11 hoặc 3.12, Node.js 18 trở lên, Groq key và Gemini key.

```bash
# Backend: http://localhost:8000/docs
cd backend
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env              # rồi điền GROQ_API_KEY, GEMINI_API_KEY
python -m app.ingest --jsonl ../eval/fixtures/jobs.jsonl
uvicorn app.main:app --reload
```

```bash
# Frontend: http://localhost:5173 (terminal khác)
cd frontend
npm install
npm run dev
```

Chấm CV và Trợ lý cần model giải thích: chạy theo [llm/serving/](llm/serving/README.md), hoặc đặt `EXPLAIN_MODEL=groq-gpt-oss` trong `backend/.env`.

Chạy test từ thư mục gốc: `pytest -q backend/tests`. Script đánh giá nằm trong [eval/](eval/).

## Hạn chế

Chưa có đăng nhập, nên bộ nhớ và lịch sử của agent dùng chung cho mọi người dùng.
