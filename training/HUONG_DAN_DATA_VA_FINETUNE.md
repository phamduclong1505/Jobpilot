# Hướng dẫn: xử lý dữ liệu và fine-tune LLM giải thích (Match)

## 1. Bối cảnh: vì sao LLM chỉ "giải thích"

Tính năng Match chạy 2 bước:

1. **Classifier ML** (TF-IDF, `training/train_classifier.py`, dữ liệu `data/ml/`) quyết định nhãn
   `Good Fit` / `Potential Fit` / `No Fit` và điểm.
2. **LLM fine-tune** (Qwen2.5-1.5B + QLoRA) nhận CV + JD + nhãn đã quyết định, và chỉ viết phần giải thích:
   `matched_skills`, `missing_skills`, `reason`. LLM không được đổi nhãn.

Vì vậy dữ liệu train của LLM dùng prompt `prompts.EXPLAIN_SYSTEM`, không dùng `MATCH_SYSTEM`.

## 2. Nguồn dữ liệu

- Dataset HF: `cnamuangtoun/resume-job-description-fit` (cột `resume_text`, `job_description_text`, `label`).
- 8000 cặp, nhưng chỉ có 643 CV và 351 JD khác nhau. Do đó phải chia theo CV để tránh rò rỉ dữ liệu.
- Code dùng chung: `data/splits.py` (`load_rows`, `norm_label`, `split_by_resume_n`, `split_random`).

## 3. Xử lý dữ liệu: `data/prepare_llm_data.py`

Chạy từ thư mục gốc, dùng venv của backend (cần key Groq trong `.env`):

```
pip install datasets openai python-dotenv
python data/prepare_llm_data.py --n-train 600 --n-test 300 --teacher groq-gpt-oss
```

Các bước:

1. Gộp mọi split của dataset, rồi chuẩn hóa nhãn về 3 lớp (`norm_label`).
2. **Chia theo CV** (`split_by_resume_n`, seed 42): gom mẫu theo CV và lấy CV cho test đến khi đủ
   `--n-test` mẫu. Không CV nào nằm ở cả train và test.
3. **test.jsonl** (300 mẫu): dùng `MATCH_SYSTEM`, đáp án chỉ là `{"label": ...}` (nhãn gốc), không cần
   teacher. File được ghi lại mỗi lần chạy và kết quả luôn như nhau. Dùng cho `eval/run_model_compare.py`.
4. **train.jsonl** (`--n-train` mẫu, **cân bằng** `n_train/3` mẫu mỗi nhãn):
   - input = `EXPLAIN_SYSTEM` + CV + JD (cắt `MAX_CHARS`) + nhãn gốc;
   - output = JSON `{matched_skills, missing_skills, reason}` do model **teacher** (`groq-gpt-oss`,
     gpt-oss-120b qua Groq) viết;
   - mỗi dòng có thêm `gold_label` và `key` (sha1 của CV+JD) để chạy tiếp mà không trùng mẫu.
5. Xử lý lỗi teacher:
   - gặp 429 thì chờ đúng thời gian API báo, rồi thử lại;
   - nếu phải chờ quá `--max-wait` (mặc định 900s), xem như **hết quota**: script dừng và giữ lại các mẫu đã ghi;
   - JSON hỏng hoặc thiếu trường thì bỏ mẫu đó và lấy mẫu dự phòng cùng nhãn.
6. Script sinh lần lượt theo nhãn: Good Fit trước, rồi Potential Fit, rồi No Fit.
   Nếu dừng giữa chừng, file sẽ **lệch nhãn**. Phải chạy lại cho đủ rồi mới train.

**Chạy tiếp:** dùng lại đúng lệnh trên, **không** thêm `--fresh`.
`--fresh` xóa train/test cũ và làm lại từ đầu; chỉ dùng khi đổi prompt hoặc định dạng
(script tự báo khi cần).

Kiểm tra tiến độ:

```
python -X utf8 -c "import json,collections;print(collections.Counter(json.loads(l)['gold_label'] for l in open('data/train.jsonl',encoding='utf-8')))"
```

Train được khi có đủ khoảng 200 mẫu cho mỗi nhãn.

## 4. Fine-tune: `training/train_unsloth.py` (Kaggle/Colab, GPU T4)

1. Upload `data/train.jsonl` làm Kaggle Dataset (hoặc đẩy lên HF Hub).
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
| Validation | tách 5% từ train, eval mỗi 50 bước, cuối cùng in perplexity |

- Chỉ tính loss trên câu trả lời của assistant (`train_on_responses_only`, template ChatML của Qwen).
- Kết quả: adapter `HF_REPO-lora` và `HF_REPO-GGUF` (q4_k_m) trên HF Hub, dùng cho `serving/`.

## 5. Đánh giá

- Phân loại: `eval/run_model_compare.py` so sánh classifier ML với LLM trên cùng tập test tách theo CV
  (`data/test.jsonl`).
- Phần giải thích: kiểm tra thủ công vài mẫu (skill có thật trong CV/JD không, `reason` có khớp nhãn không).

## 6. Trạng thái (12/12/2026)

- `test.jsonl`: 300 mẫu (171 No Fit / 69 Potential Fit / 60 Good Fit).
- `train.jsonl`: 73/600 mẫu, tất cả là Good Fit (đã dừng vì hết quota teacher). Đang chạy tiếp.
