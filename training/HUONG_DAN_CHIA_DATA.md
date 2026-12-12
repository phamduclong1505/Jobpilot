# Hướng dẫn chung: xử lý và chia dữ liệu Match (ML và LLM fine-tune)

Tài liệu này mô tả phần **dùng chung** cho cả hai model của tính năng Match:

- **ML (classifier)**: quyết định nhãn `Good Fit` / `Potential Fit` / `No Fit` và điểm.
- **LLM fine-tune (Qwen2.5-1.5B + QLoRA)**: chỉ viết phần giải thích cho nhãn đã có
  (`matched_skills`, `missing_skills`, `reason`).

Hai model dùng **cùng một bộ dữ liệu đã làm sạch** và **cùng một cách chia train/val/test**.
Hướng dẫn riêng cho từng model (features, cách train, cách đánh giá) nằm ở các tài liệu riêng.

## 1. Nguồn dữ liệu

| | |
|---|---|
| Dataset | `cnamuangtoun/resume-job-description-fit` (Hugging Face) |
| Cột | `resume_text`, `job_description_text`, `label` |
| Quy mô | 8000 cặp CV–JD, nhưng chỉ có **643 CV** và **351 JD** khác nhau |
| Nhãn | 3 lớp, khoảng 50% `No Fit`, 25% `Potential Fit`, 25% `Good Fit` |

Vì mỗi CV xuất hiện trong nhiều cặp, số mẫu thực sự độc lập chỉ gần với 643. Điều này quyết định cách chia ở mục 4.

## 2. Làm sạch văn bản

Áp dụng giống nhau cho CV và JD, cho cả hai model, lúc train và lúc chạy thật:

1. Chuẩn hoá Unicode (NFKC), đổi ký tự lạ về ký tự thường: `\xa0`, ký tự zero-width, các loại gạch nối
   và ngoặc kép đặc biệt, dấu chấm đầu dòng `•`.
2. **Tách tiêu đề dính liền nội dung**: trong dữ liệu gốc, 630/643 CV có kiểu `SkillsJava`,
   `Professional SummaryArdent`. Sau khi tách: `Skills` xuống dòng rồi tới `Java`.
   Danh sách tiêu đề cố định nằm trong code (`HEADERS`).
3. Gộp khoảng trắng thừa và dòng trống thừa.

Kết quả kiểm tra: còn 1/643 CV dính tiêu đề, không còn ký tự lạ.

## 3. Bỏ trùng

- Các cặp CV–JD giống nhau sau khi làm sạch được gộp lại, chỉ giữ một.
- Cặp trùng nhưng **mâu thuẫn nhãn** thì bỏ hết, vì không biết nhãn nào đúng.

Kết quả: 8000 → **7987 cặp** (bỏ 1 dòng trùng và 6 cặp mâu thuẫn nhãn).

## 4. Chia train / val / test theo CV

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

## 5. Khoá mẫu (`key`)

Mỗi cặp có `key` = 16 ký tự đầu của sha1(`CV gốc` + `\x00` + `JD gốc`), tính trên **văn bản chưa làm sạch**.

- Key không đổi khi sửa cách làm sạch, nên đáp án teacher đã tạo cho LLM vẫn dùng lại được.
- Dùng key để kiểm tra một mẫu nằm ở tập nào, và để ghép kết quả giữa các model.

## 6. Hai model dùng chung cách chia thế nào

Hai script chạy cùng một hàm tiền xử lý (mục 2–4), cùng seed 42 và tỉ lệ 70/15/15,
nên ra **cùng một cách chia CV**. Mỗi script tự chạy, không đọc output của script kia.

| | ML (classifier) | LLM fine-tune (giải thích) |
|---|---|---|
| Tiền xử lý và cách chia CV | Mục 2–4 | Giống hệt ML |
| Train | 5578 cặp (dùng hết) | 1200 cặp lấy ngẫu nhiên trong train |
| Val | 1290 cặp | 150 cặp lấy ngẫu nhiên trong val |
| Test | 1119 cặp | 150 cặp lấy ngẫu nhiên trong test |
| Cần gọi API | Không | Có: teacher viết đáp án cho từng mẫu |

- Một CV ở tập train của ML thì cũng ở tập train của LLM, và tương tự với val và test.
  Nhờ vậy, khi ghép hai model thành pipeline và đo trên test, không model nào đã thấy các CV đó.
- LLM chỉ lấy một phần vì mỗi mẫu tốn một lần gọi teacher và thời gian train trên GPU T4.
  Không cân bằng nhãn; tỉ lệ nhãn theo dữ liệu gốc.

## 7. Script và file

| Script | Output (không vào git, sinh lại được) | Trạng thái |
|---|---|---|
| `data/prepare_ml_data.py` | `data/ml/train.jsonl`, `val.jsonl`, `test.jsonl`; mỗi dòng `{key, resume, jd, label}` | Đã chạy |
| `data/prepare_llm_data.py` | `data/llm/train.jsonl` (1200), `val.jsonl` (150), `test.jsonl` (150); cache đáp án teacher `data/cache/teacher.jsonl` | Đang tạo |

```
python data/prepare_ml_data.py     # không gọi API, khoảng 1 phút
```

Hai script chạy độc lập, không cần theo thứ tự. Script LLM không đọc `data/ml/` mà gọi lại đúng hàm tiền xử lý của ML (`prepared_splits`), nên ra cùng cách chia CV.

## 8. Tài liệu riêng (sẽ viết)

- Hướng dẫn ML: features, train classifier, calibration, đánh giá
  (xem thêm đề xuất trong `training/de_xuat_classifier.md`).
- Hướng dẫn LLM fine-tune: tạo đáp án teacher, train QLoRA trên Kaggle, đánh giá phần giải thích.
