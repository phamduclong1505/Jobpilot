# Hướng dẫn: fine-tune LLM giải thích (Match)

Tiến độ: [TIEN_DO_LLM.md](TIEN_DO_LLM.md).

## 1. Bối cảnh: vì sao LLM chỉ "giải thích"

Tính năng Match chạy 2 bước:

1. **Classifier ML** (đang làm theo `ml/HUONG_DAN.md`, dữ liệu `ml/data/`) quyết định nhãn
   `Fit` / `No Fit` và điểm.
2. **LLM fine-tune** (Qwen2.5-1.5B + QLoRA) nhận CV + JD + nhãn đã quyết định, và chỉ viết phần giải thích:
   `matched_skills`, `missing_skills`, `reason`. LLM không được đổi nhãn.

Vì vậy dữ liệu train của LLM dùng prompt `prompts.EXPLAIN_SYSTEM`, không dùng `MATCH_SYSTEM`.

## 2. Tạo dữ liệu fine-tune: `llm/prepare_data.py`

```
python llm/prepare_data.py --teacher gemini-flash --sleep 7
```

### Nguồn, làm sạch và chia theo CV

#### Nguồn dữ liệu

| | |
|---|---|
| Dataset | `cnamuangtoun/resume-job-description-fit` (Hugging Face) |
| Cột | `resume_text`, `job_description_text`, `label` |
| Quy mô | 8000 cặp CV–JD, nhưng chỉ có **643 CV** và **351 JD** khác nhau |
| Nhãn | 3 lớp, khoảng 50% `No Fit`, 25% `Potential Fit`, 25% `Good Fit`. Bỏ trùng và chia tập theo 3 nhãn gốc (giống `ml/`), sau đó gộp `Good Fit` + `Potential Fit` thành **`Fit`**: dữ liệu fine-tune chỉ có `Fit` / `No Fit` |

Vì mỗi CV xuất hiện trong nhiều cặp, số mẫu thực sự độc lập chỉ gần với 643. Điều này quyết định cách chia ở mục 4.

#### Làm sạch văn bản

Áp dụng giống nhau cho CV và JD, cho cả hai model, lúc train và lúc chạy thật:

1. Chuẩn hoá Unicode (NFKC), đổi ký tự lạ về ký tự thường: `\xa0`, ký tự zero-width, các loại gạch nối
   và ngoặc kép đặc biệt, dấu chấm đầu dòng `•`.
2. **Tách tiêu đề dính liền nội dung**: trong dữ liệu gốc, 630/643 CV có kiểu `SkillsJava`,
   `Professional SummaryArdent`. Sau khi tách: `Skills` xuống dòng rồi tới `Java`.
   Danh sách tiêu đề cố định nằm trong code (`HEADERS`).
3. Gộp khoảng trắng thừa và dòng trống thừa.

Kết quả kiểm tra: còn 1/643 CV dính tiêu đề, không còn ký tự lạ.

#### Bỏ trùng

- Các cặp CV–JD giống nhau sau khi làm sạch được gộp lại, chỉ giữ một.
- Cặp trùng nhưng **mâu thuẫn nhãn** thì bỏ hết, vì không biết nhãn nào đúng.

Kết quả: 8000 → **7987 cặp** (bỏ 1 dòng trùng và 6 cặp mâu thuẫn nhãn).

#### Chia train / val / test theo CV

**Nguyên tắc: không CV nào nằm ở hai tập.**

Trước đây dữ liệu được chia ngẫu nhiên từng cặp, nên cùng một CV nằm ở cả train và test.
Model học thuộc CV, cho kết quả ảo: classifier đạt 69.7% khi chia ngẫu nhiên, nhưng chỉ còn 54.5% khi chia theo CV.

Cách chia:
1. Gom các cặp theo CV.
2. Gán cho mỗi CV nhãn chiếm đa số trong các cặp của nó, rồi phân tầng theo nhãn đó
   để ba tập có tỉ lệ nhãn gần nhau.
3. Trong từng tầng, xáo trộn CV (seed 42) và chia theo **số CV**: 70% train, 15% val, 15% test.

| Tập | Số CV | Số cặp | No Fit / Potential Fit / Good Fit | Dùng để |
|---|---|---|---|---|
| train | 449 | 5578 | 2812 / 1380 / 1386 | Train model |
| val | 97 | 1290 | 631 / 318 / 341 | So sánh model, chỉnh tham số, theo dõi overfit |
| test | 97 | 1119 | 550 / 300 / 269 | Đo **một lần** khi đã chốt model |

Lưu ý:
- JD vẫn có thể xuất hiện ở nhiều tập. Model so sánh cặp CV–JD nên ảnh hưởng nhỏ.
- Không dùng k-fold. Chênh lệch dưới khoảng 2–3 điểm phần trăm giữa hai model được coi là không khác nhau.
- Không nhìn kết quả trên test khi còn đang chỉnh model. Mọi so sánh trong lúc phát triển làm trên val.

#### Khoá mẫu (`key`)

Mỗi cặp có `key` = 16 ký tự đầu của sha1(`CV gốc` + `\x00` + `JD gốc`), tính trên **văn bản chưa làm sạch**.

- Key không đổi khi sửa cách làm sạch, nên đáp án teacher đã tạo cho LLM vẫn dùng lại được.
- Dùng key để kiểm tra một mẫu nằm ở tập nào, và để ghép kết quả giữa các model.

Lượng mẫu LLM dùng so với toàn bộ (ML dùng hết):

| | ML (classifier) | LLM fine-tune (giải thích) |
|---|---|---|
| Tiền xử lý và cách chia CV | Mục 2–4 | Giống hệt ML |
| Train | 5578 cặp (dùng hết) | 1200 cặp lấy ngẫu nhiên trong train |
| Val | 1290 cặp | 150 cặp lấy ngẫu nhiên trong val |
| Test | 1119 cặp | 150 cặp lấy ngẫu nhiên trong test |
| Cần gọi API | Không | Có: teacher viết đáp án cho từng mẫu |

LLM chỉ lấy một phần vì mỗi mẫu tốn một lần gọi teacher và thời gian train trên GPU T4.

**Chọn mẫu**
- Tiền xử lý: gọi `prepared_splits()` trong cùng file `llm/prepare_data.py` (làm sạch, bỏ trùng, chia theo CV 70/15/15, seed 42). Không đọc `ml/data/`.
- Trong mỗi tập train/val/test, lấy ngẫu nhiên (seed 42) số mẫu cần dùng.
- Không cân bằng nhãn: tỉ lệ nhãn theo dữ liệu gốc.
- Số mẫu mặc định: 1200 train, 150 val, 150 test (`--n-train`, `--n-val`, `--n-test`).
  Lượng này vừa thời gian train trên GPU T4 và quota teacher.

**Định dạng mỗi mẫu** (`llm/data/{train,val,test}.jsonl`)
- `messages`: system = `prompts.EXPLAIN_SYSTEM`; user = CV + JD (đã làm sạch, cắt 4000 ký tự) + nhãn gốc;
  assistant = JSON `{matched_skills, missing_skills, reason}` do **teacher** viết
  (`gemini-flash` hoặc `groq-gpt-oss`, xem `backend/app/llm.py`).
- `gold_label` (`Fit` / `No Fit`), `key` (giống `key` bên ML).

**Gọi teacher**
- Mọi đáp án teacher được lưu theo `key` vào `llm/data/cache/teacher.jsonl` và không bao giờ gọi lại.
  Cache đã có sẵn 650 đáp án từ các lần chạy trước.
- Gặp 429 thì chờ đúng thời gian API báo, rồi thử lại. Chờ quá `--max-wait` (900s) thì xem như **hết quota**:
  script dừng và giữ các mẫu đã ghi. Chạy lại đúng lệnh để tiếp tục.
- JSON hỏng hoặc thiếu trường thì bỏ mẫu đó.
- Có thể đổi teacher giữa chừng: dữ liệu sẽ trộn văn phong của hai teacher, nhưng cùng định dạng.

**Không nằm trong script này:** tập test so sánh model chọn nhãn (`data/test.jsonl`,
prompt `MATCH_SYSTEM`) cho `eval/run_model_compare.py`. Cần chuyển sang lấy từ `ml/test` (việc còn lại).

## 4. Fine-tune: `llm/train_unsloth.py` (Kaggle/Colab, GPU T4)

1. Upload `llm/data/train.jsonl` làm Kaggle Dataset (hoặc đẩy lên HF Hub).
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
| Validation | `llm/data/val.jsonl` (upload cùng train.jsonl); không có thì tách 5% từ train. Eval mỗi 50 bước, cuối cùng in perplexity |

- Chỉ tính loss trên câu trả lời của assistant (`train_on_responses_only`, template ChatML của Qwen).
- Kết quả: adapter `HF_REPO-lora` và `HF_REPO-GGUF` (q4_k_m) trên HF Hub, dùng cho `llm/serving/`.

## 5. Đánh giá

- Dùng `llm/data/test.jsonl`, chỉ đo khi đã chốt cấu hình train (so sánh trong lúc phát triển làm trên val).
- Chấm phần giải thích: JSON hợp lệ; skill trong `matched_skills` / `missing_skills` có thật trong CV/JD không;
  `reason` có khớp nhãn không; độ trễ.
- So với: Qwen gốc chưa fine-tune, teacher qua API, và mẫu câu điền sẵn. Script eval này chưa có.

## 6. Trạng thái (12/12/2026)

- `ml/data/`: đã tạo theo cách mới (5578 / 1290 / 1119 cặp).
- `llm/data/`: đang tạo bằng Gemini. 647 mẫu dùng lại từ cache (470 train / 89 val / 88 test), còn khoảng 850 lần gọi teacher.
