# Tiến độ: LLM fine-tune giải thích cho Match

Hướng dẫn: [HUONG_DAN_FINETUNE.md](HUONG_DAN_FINETUNE.md). Dữ liệu và cách chia dùng chung với ML: [HUONG_DAN_CHIA_DATA.md](HUONG_DAN_CHIA_DATA.md).

Cập nhật: 12/12/2026

## Tổng quan

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Tạo dữ liệu: teacher viết `matched_skills`, `missing_skills`, `reason` | ⏳ Đang làm: 476/1500 mẫu |
| 2 | Fine-tune QLoRA Qwen2.5-1.5B trên Kaggle (`training/train_unsloth.py`) | ⏸ Chờ đủ dữ liệu. Chưa train lần nào |
| 3 | Đánh giá phần giải thích trên `data/llm/test.jsonl` | ⏸ Chưa có script eval |
| 4 | Deploy GGUF bằng llama.cpp (`serving/`), nối vào app | ⏸ Chờ |

## Bước 1: dữ liệu (đang làm)

- Script: `data/prepare_llm_data.py`. Tiền xử lý và cách chia CV giống hệt ML (gọi `prepared_splits()` của `data/prepare_ml_data.py`).
- Mỗi tập lấy ngẫu nhiên (seed 42), không cân bằng nhãn.
- Prompt: `EXPLAIN_SYSTEM`; input là CV + JD đã làm sạch (cắt 4000 ký tự) + nhãn gốc.
- Teacher: `gemini-flash` (Gemini 2.5 Flash). Một phần đáp án cũ do `groq-gpt-oss` viết.
- Cache đáp án teacher theo `key`: `data/cache/teacher.jsonl` (không vào git, **nên sao lưu**; mất là phải gọi API lại).
- Cache chỉ lưu `key` và `target`, **không lưu tên model**, nên không biết đáp án nào do Gemini, đáp án nào do Groq viết.
  Nên sửa `prepare_llm_data.py` để lưu thêm tên model (như `data/extracted/` của ML).

| File | Đã có | Cần | Nhãn (No / Good / Potential) |
|---|---|---|---|
| `data/llm/train.jsonl` | **476** | 1200 | 179 / 150 / 147 |
| `data/llm/val.jsonl` | 0 | 150 | — |
| `data/llm/test.jsonl` | 0 | 150 | — |

- Cache có 656 đáp án. Khoảng 177 đáp án thuộc CV của val và test, sẽ được dùng lại khi script tạo hai tập đó.
- Còn khoảng **850 lần gọi teacher**.
- **Đang dừng:** hết quota miễn phí trong ngày của Gemini (lỗi 429 "exceeded your current quota"). Quota của Groq cũng đã hết hôm nay.

Chạy tiếp khi có quota (tự bỏ qua mẫu đã có trong cache):

```
python data/prepare_llm_data.py --teacher gemini-flash --sleep 7
# hoặc: --teacher groq-gpt-oss
```

Muốn xong nhanh hơn: giảm số mẫu, ví dụ `--n-train 600`.

## Bước 2: fine-tune (chưa làm)

- `training/train_unsloth.py` đã sửa: tự dùng `val.jsonl` nằm cạnh `train.jsonl` làm validation; nếu không có thì tách 5% từ train.
  Mới kiểm tra cú pháp, chưa chạy thật trên Kaggle.
- Khi chạy: upload `data/llm/train.jsonl` và `val.jsonl` lên cùng một Kaggle Dataset. **Không upload `test.jsonl`.**
- Lưu ý thời gian: 1200 mẫu × 2 epoch trên GPU T4 ước tính vài giờ. Chưa đo thật.

## Bước 3: đánh giá (chưa có)

Cần viết script chấm phần giải thích trên `data/llm/test.jsonl`:
- JSON hợp lệ;
- skill trong `matched_skills` và `missing_skills` có thật trong CV và JD không;
- `reason` có khớp nhãn không;
- độ trễ.

So model fine-tune với: Qwen gốc chưa fine-tune, teacher qua API, và mẫu câu điền sẵn.

## Lịch sử dữ liệu

- Bản đầu: 600 mẫu cân bằng (200 mỗi nhãn), chia theo CV theo cách cũ, văn bản thô. Teacher là gpt-oss (164 mẫu), phần còn lại do Gemini viết.
- Sau đó đổi sang tiền xử lý và chia CV chung với ML. Mọi đáp án cũ được giữ trong cache và dùng lại theo `key`.
