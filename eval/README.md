# Eval

Chạy từ gốc repo, vd `python eval/run_retrieval.py`. Kết quả ghi vào `results/<eval>/summary.md`.

| Script | Đo |
|---|---|
| `run_retrieval.py` | recall, MRR, nDCG, độ trễ (`--ci`: offline, fail nếu dưới ngưỡng) |
| `run_generation.py` | faithfulness, trích dẫn, từ chối đúng, chống injection |
| `run_agent.py` | tỉ lệ hoàn thành, bước, token, chi phí, thời gian |
| `datasets/make_retrieval_queries.py` | sinh bộ query có nhãn từ corpus thật |

Gặp 429 trên Groq free: đặt `LLM_MAX_RETRIES=10`.
