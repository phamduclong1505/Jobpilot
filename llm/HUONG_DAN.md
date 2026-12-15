# LLM: fine-tune giải thích Match

Classifier ([ml/](../ml/HUONG_DAN.md)) quyết định nhãn; LLM (Qwen2.5-1.5B + QLoRA) chỉ viết `matched_skills`, `missing_skills`, `reason`, không đổi nhãn. Prompt: `prompts.EXPLAIN_SYSTEM`.

## 1. Dữ liệu
```
python llm/prepare_data.py   # đã tạo xong: dựng lại từ cache, không gọi teacher
```
- Tiền xử lý và chia theo CV giống hệt `ml/`, rồi lấy ngẫu nhiên 828 / 98 / 98 mẫu (`--n-train/--n-val/--n-test`).
- Teacher (Gemini Flash + Groq gpt-oss) viết đáp án JSON; cache theo `key` ở `llm/data/cache/teacher.jsonl` (không gọi lại, nên sao lưu). Cache lưu tên teacher (mẫu trước 15/12/2026 không có).

## 2. Train (`llm/train_unsloth.py`, Kaggle T4)
Upload `train.jsonl` + `val.jsonl` (không upload test), thêm secret `HF_TOKEN`, chạy script.
Cấu hình: 4-bit, LoRA r=16, max_len 4096, batch 16, 2 epoch, lr 2e-4, chỉ tính loss trên câu trả lời.
Output: adapter + GGUF q4_k_m trên HF Hub → chạy bằng [serving/](serving/README.md).

## 3. Đánh giá (chưa có script)
Trên test: JSON hợp lệ, skill có thật trong CV/JD, `reason` khớp nhãn, độ trễ. So với Qwen gốc và teacher.

## Kết quả 
Fine-tune trên Kaggle T4, đánh giá trên val (98 mẫu, chia theo CV), chỉ tính trên phần câu trả lời. Chi tiết: [metrics.json](metrics.json).

| | Qwen2.5-1.5B gốc | Sau fine-tune |
|---|---|---|
| eval_loss | 1.360 | **0.742** |
| Perplexity | 3.89 | **2.10** (giảm 46%) |
| P(token đúng) trung bình nhân (= 1/perplexity) | ~26% | **~48%** |

Perplexity = e^loss, luôn ≥ 1 (1 là hoàn hảo): tương đương model phân vân giữa ~N token cho mỗi bước. Chỉ đo mức giống đáp án teacher, chưa đo độ đúng: JSON hợp lệ, skill có thật... là phần Đánh giá (mục 3), chưa làm.
