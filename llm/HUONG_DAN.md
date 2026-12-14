# LLM: fine-tune giải thích Match

Classifier ([ml/](../ml/HUONG_DAN.md)) quyết định nhãn; LLM (Qwen2.5-1.5B + QLoRA) chỉ viết `matched_skills`, `missing_skills`, `reason`, không đổi nhãn. Prompt: `prompts.EXPLAIN_SYSTEM`. Tiến độ: [TIEN_DO_LLM.md](TIEN_DO_LLM.md).

## 1. Dữ liệu
```
python llm/prepare_data.py --teacher gemini-flash --sleep 7   # hoặc --teacher groq-gpt-oss
```
- Tiền xử lý và chia theo CV giống hệt `ml/`, rồi lấy ngẫu nhiên 1200 / 150 / 150 mẫu (`--n-train/--n-val/--n-test`).
- Teacher viết đáp án JSON; cache theo `key` ở `llm/data/cache/teacher.jsonl` (không gọi lại, nên sao lưu).
- Hết quota (chờ 429 > 900s) thì dừng; chạy lại đúng lệnh để tiếp tục.

## 2. Train (`llm/train_unsloth.py`, Kaggle T4)
Upload `train.jsonl` + `val.jsonl` (không upload test), thêm secret `HF_TOKEN`, chạy script.
Cấu hình: 4-bit, LoRA r=16, max_len 4096, batch 16, 2 epoch, lr 2e-4, chỉ tính loss trên câu trả lời.
Output: adapter + GGUF q4_k_m trên HF Hub → chạy bằng [serving/](serving/README.md).

## 3. Đánh giá (chưa có script)
Trên test: JSON hợp lệ, skill có thật trong CV/JD, `reason` khớp nhãn, độ trễ. So với Qwen gốc và teacher.
