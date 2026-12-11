# Eval

Chạy từ thư mục gốc của repo, ví dụ `python eval/run_retrieval.py`.

```
eval/
├── run_retrieval.py      Retrieval: recall@k, MRR, nDCG, độ trễ. --ci: chạy offline trên fixtures, fail nếu dưới ngưỡng
├── run_generation.py     Hỏi đáp RAG: faithfulness, relevance, trích dẫn, từ chối đúng, chống prompt injection
├── run_agent.py          Agent: tỉ lệ hoàn thành task, số bước, token, chi phí, thời gian
├── run_model_compare.py  Nhãn match: classifier ML vs LLM trên cùng tập test (chạy tiếp được khi hết quota)
├── datasets/             Tạo đề cho eval trên corpus thật (không đo)
│   ├── make_retrieval_queries.py  Sinh bộ query có nhãn → retrieval_synth.jsonl
│   └── retrieval_synth.jsonl      Dữ liệu sinh ra, đọc bởi run_retrieval.py (không vào git)
├── lib/                  Code dùng chung: common.py (path, env, DB fixture), metrics.py, judge.py (LLM-as-judge)
├── fixtures/             Dữ liệu nhỏ cố định: jobs, queries, questions, agent_tasks, resumes (có trong git)
└── results/<eval>/       Mỗi eval một thư mục: summary.md có trong git, *.json và *.jsonl chi tiết thì không
```

| Script | Kết quả |
|---|---|
| `run_retrieval.py` | `results/retrieval/summary.md` (`--ci` → `results/retrieval/ci.md`, không vào git) |
| `run_generation.py` | `results/generation/summary.md` |
| `run_agent.py` | `results/agent/summary.md` |
| `run_model_compare.py --models groq-gpt-oss --per-label 20` | `results/model_compare/summary.md` (dự đoán từng mẫu: `predictions.jsonl`) |

Groq gói free giới hạn token mỗi phút. Khi gặp lỗi 429, đặt `LLM_MAX_RETRIES=10` để client chờ và thử lại.
