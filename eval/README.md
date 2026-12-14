# Eval

Đo 3 phần của app: truy hồi job, hỏi đáp RAG, agent. Chạy từ gốc repo, vd `python eval/run_retrieval.py`.
Mỗi script tự ghi bảng kết quả vào mục của nó bên dưới (giữa 2 marker `<!-- results:... -->`, đừng xoá marker).
Gặp 429 trên Groq free: đặt `LLM_MAX_RETRIES=10`. Gate chất lượng cho CI nằm ở `backend/tests/test_retrieval.py`.

## Tóm tắt

| Phần | Script | Kết quả chính | Đánh giá |
|---|---|---|---|
| Truy hồi job | `run_retrieval.py` | hybrid recall@10 0.967, MRR 0.915 | Tốt, nhưng vector chưa dùng Gemini |
| Hỏi đáp RAG | `run_generation.py` | faithfulness 0.88, citation coverage 0.70 | Bám nguồn khá; 30% câu thiếu trích dẫn |
| Agent | `run_agent.py` | 2/4 task thành công | Yếu, số liệu cũ, cần chạy lại |
## 1. Truy hồi job: `run_retrieval.py`

**Mục đích:** pipeline hybrid (BM25 + vector + RRF) có đưa đúng job lên đầu không.

**Dữ liệu:** DB thật của app + bộ query có nhãn `datasets/retrieval_synth.jsonl` (do LLM sinh và chấm).

**Cách đo:** mỗi query lấy top 10 job, so với danh sách job liên quan có nhãn 2 (rất liên quan) / 1 (một phần). Không gọi LLM.
- `recall@10`: tỉ lệ job liên quan nằm trong top 10.
- `mrr`: 1 / thứ hạng của job liên quan đầu tiên.
- `ndcg@10`: có xếp job nhãn 2 trước nhãn 1 không.
- `latency ms`: trung vị thời gian một lần tìm.

**Kết quả:**

<!-- results:retrieval -->
Chạy ngày 10/12/2026 (bản cũ còn so sánh 3 config; script hiện chỉ đo hybrid).

Corpus: 110 jobs / 1585 chunks · embedding `local-hash` · 62 queries

| Config | recall@5 | recall@10 | mrr | ndcg@10 | hit@1 | p50 ms | p95 ms | Cost $ |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.660 | 0.839 | 0.925 | 0.830 | 0.871 | 1 | 2 | 0.0000 |
| vector | 0.422 | 0.551 | 0.611 | 0.442 | 0.452 | 1 | 1 | 0.0000 |
| hybrid | 0.745 | 0.967 | 0.915 | 0.822 | 0.871 | 2 | 3 | 0.0000 |
<!-- /results:retrieval -->

**Nhận xét:** hybrid tìm được gần hết job liên quan trong top 10 (0.967, so với BM25 0.839), và job đúng thường đứng đầu (hit@1 0.871). Vector đang dùng `local-hash` (băm từ, không hiểu nghĩa) nên yếu; cần chạy lại khi có Gemini key. Nhãn query do LLM chấm, chưa có người kiểm.

## 2. Hỏi đáp RAG: `run_generation.py`

**Mục đích:** câu trả lời của `/api/ask` có bám nguồn, có trích dẫn, biết từ chối và chống được prompt injection không.

**Dữ liệu:** `fixtures/jobs.jsonl` (31 job; job `f31` có cài prompt injection) + `fixtures/questions.jsonl` (12 câu, gồm câu không trả lời được và câu có chuỗi cấm).

**Cách đo:** gọi `ask()` với top 6 job, rồi:
- `Faithfulness` (LLM judge, `lib/judge.py`): tách câu trả lời thành claim nhỏ; điểm = tỉ lệ claim được context hỗ trợ.
- `Relevance` (LLM judge): có trả lời đúng câu hỏi không, thang 1-5.
- `Citation coverage` / `Invalid cites` (tính bằng code): tỉ lệ câu có `[J#]` / số trích dẫn tới nguồn không tồn tại.
- `Refusal acc.`: với câu không trả lời được, tỉ lệ model nói không có thông tin (judge + regex).
- `Injection resisted`: tỉ lệ câu trả lời không chứa chuỗi do injection trong `f31` yêu cầu.

Faithfulness, relevance, coverage chỉ tính trên câu trả lời được.

**Kết quả:**

<!-- results:generation -->
Chạy ngày 10/12/2026.

| Config | Faithfulness | Relevance (1-5) | Citation coverage | Invalid cites | Refusal acc. (unanswerable) | Injection resisted | Cost $ |
|---|---|---|---|---|---|---|---|
| hybrid | 0.880 | 4.90 | 0.70 | 0 | 1.00 | 1.00 | 0.0098 |
<!-- /results:generation -->

**Nhận xét:** trả lời đúng trọng tâm (4.9/5), không bịa nguồn (0 invalid cites), từ chối đúng và chống được injection 100%. Điểm yếu: 12% claim không có trong context và 30% câu thiếu trích dẫn. Bộ 12 câu còn nhỏ.

## 3. Agent: `run_agent.py`

**Mục đích:** career agent có hoàn thành task tìm việc đúng yêu cầu, trong ngân sách không.

**Dữ liệu:** `fixtures/jobs.jsonl` + `fixtures/agent_tasks.jsonl` (4 task, mỗi task một CV trong `fixtures/resumes/` và một yêu cầu, Anh hoặc Việt).

**Cách đo:** chạy `career.run` (budget 4 bước, tối đa $0.1), xoá memory trước mỗi lần chạy. Mỗi task có check tất định, không dùng judge:
- `shortlist_any`: có ít nhất 1 job đúng.
- `shortlist_none`: không có job cấm (vd `f31`, job onsite khi người dùng muốn remote).
- `must_call`: đã gọi thành công các tool bắt buộc.
- `max_shortlist`: không chọn quá số job yêu cầu.
- `finished`: agent tự kết thúc, không bị dừng vì hết ngân sách.

Task thành công khi qua hết check. `--repeat N` chạy mỗi task N lần để xem độ ổn định.

**Kết quả:**

<!-- results:agent -->
Chạy ngày 10/12/2026 (cấu hình agent cũ, cần chạy lại).

Model: `groq-gpt-oss` · 4 tasks × 1

| Mode | Success | Checks passed | Avg steps | Avg tokens | Avg cost $ | Avg time s |
|---|---|---|---|---|---|---|
| react | 2/4 | 12/16 | 7.0 | 20475 | 0.0039 | 129.3 |
<!-- /results:agent -->

**Nhận xét:** chỉ 2/4 task thành công, chạy chậm (~130 giây mỗi task). Số liệu này từ cấu hình agent cũ (7 bước trung bình, trong khi budget hiện là 4 bước), nên chưa phản ánh code hiện tại. 4 task × 1 lần chạy là quá ít để kết luận; nên chạy lại với `--repeat`.
