# Hướng dẫn: fine-tune LLM giải thích (Match)

Nguồn dữ liệu, làm sạch, bỏ trùng và cách chia train/val/test dùng chung với classifier ML, xem [HUONG_DAN_CHIA_DATA.md](HUONG_DAN_CHIA_DATA.md). Tài liệu này chỉ nói phần riêng của LLM.

## 1. Bối cảnh: vì sao LLM chỉ "giải thích"

Tính năng Match chạy 2 bước:

1. **Classifier ML** (đang làm theo `training/de_xuat_classifier.md`, dữ liệu `data/ml/`) quyết định nhãn
   `Good Fit` / `Potential Fit` / `No Fit` và điểm.
2. **LLM fine-tune** (Qwen2.5-1.5B + QLoRA) nhận CV + JD + nhãn đã quyết định, và chỉ viết phần giải thích:
   `matched_skills`, `missing_skills`, `reason`. LLM không được đổi nhãn.

Vì vậy dữ liệu train của LLM dùng prompt `prompts.EXPLAIN_SYSTEM`, không dùng `MATCH_SYSTEM`.

## 2. Tạo dữ liệu fine-tune: `data/prepare_llm_data.py`

```
python data/prepare_llm_data.py --teacher gemini-flash --sleep 7
```

**Chọn mẫu**
- Tiền xử lý giống ML: gọi `prepared_splits()` của `data/prepare_ml_data.py` (làm sạch, bỏ trùng, chia theo CV 70/15/15, seed 42). Không đọc `data/ml/`.
- Trong mỗi tập train/val/test, lấy ngẫu nhiên (seed 42) số mẫu cần dùng.
- Không cân bằng nhãn: tỉ lệ nhãn theo dữ liệu gốc.
- Số mẫu mặc định: 1200 train, 150 val, 150 test (`--n-train`, `--n-val`, `--n-test`).
  Lượng này vừa thời gian train trên GPU T4 và quota teacher.

**Định dạng mỗi mẫu** (`data/llm/{train,val,test}.jsonl`)
- `messages`: system = `prompts.EXPLAIN_SYSTEM`; user = CV + JD (đã làm sạch, cắt 4000 ký tự) + nhãn gốc;
  assistant = JSON `{matched_skills, missing_skills, reason}` do **teacher** viết
  (`gemini-flash` hoặc `groq-gpt-oss`, xem `backend/app/llm.py`).
- `gold_label`, `key` (giống `key` bên ML).

**Gọi teacher**
- Mọi đáp án teacher được lưu theo `key` vào `data/cache/teacher.jsonl` và không bao giờ gọi lại.
  Cache đã có sẵn 650 đáp án từ các lần chạy trước.
- Gặp 429 thì chờ đúng thời gian API báo, rồi thử lại. Chờ quá `--max-wait` (900s) thì xem như **hết quota**:
  script dừng và giữ các mẫu đã ghi. Chạy lại đúng lệnh để tiếp tục.
- JSON hỏng hoặc thiếu trường thì bỏ mẫu đó.
- Có thể đổi teacher giữa chừng: dữ liệu sẽ trộn văn phong của hai teacher, nhưng cùng định dạng.

**Không nằm trong script này:** tập test so sánh model chọn nhãn (`data/test.jsonl`,
prompt `MATCH_SYSTEM`) cho `eval/run_model_compare.py`. Cần chuyển sang lấy từ `ml/test` (việc còn lại).

## 4. Fine-tune: `training/train_unsloth.py` (Kaggle/Colab, GPU T4)

1. Upload `data/llm/train.jsonl` làm Kaggle Dataset (hoặc đẩy lên HF Hub).
2. Notebook: bật GPU T4 và Internet; cell 1 chạy `!pip install -q unsloth`; cell 2 dán nội dung script.
3. Thêm Secrets: `HF_TOKEN` (bắt buộc để push), `WANDB_API_KEY` (không bắt buộc; nếu không có thì log TensorBoard).
4. Sửa `HF_REPO` nếu cần. Script tự tìm `train.jsonl` trong `/kaggle/input` hoặc `/content`.

Cấu hình:

| Tham số | Giá trị |
|---|---|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct`, 4-bit |
| LoRA | r=16, alpha=16, dropout=0, mọi proj attention + MLP |
| `MAX_LEN` | 4096 (mỗi mẫu khoảng 8k ký tự) |
| Batch | 2 × grad-accum 8 = 16 |
| Epoch / LR | 2 / 2e-4, cosine, warmup 3% |
| Precision | fp16 (T4 không hỗ trợ bf16), `adamw_8bit` |
| Validation | `data/llm/val.jsonl` (upload cùng train.jsonl); không có thì tách 5% từ train. Eval mỗi 50 bước, cuối cùng in perplexity |

- Chỉ tính loss trên câu trả lời của assistant (`train_on_responses_only`, template ChatML của Qwen).
- Kết quả: adapter `HF_REPO-lora` và `HF_REPO-GGUF` (q4_k_m) trên HF Hub, dùng cho `serving/`.

## 5. Đánh giá

- Dùng `data/llm/test.jsonl`, chỉ đo khi đã chốt cấu hình train (so sánh trong lúc phát triển làm trên val).
- Chấm phần giải thích: JSON hợp lệ; skill trong `matched_skills` / `missing_skills` có thật trong CV/JD không;
  `reason` có khớp nhãn không; độ trễ.
- So với: Qwen gốc chưa fine-tune, teacher qua API, và mẫu câu điền sẵn. Script eval này chưa có.

## 6. Trạng thái (12/12/2026)

- `data/ml/`: đã tạo theo cách mới (5578 / 1290 / 1119 cặp).
- `data/llm/`: đang tạo bằng Gemini. 647 mẫu dùng lại từ cache (470 train / 89 val / 88 test), còn khoảng 850 lần gọi teacher.
