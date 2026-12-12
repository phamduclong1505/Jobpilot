# Đề xuất: làm lại classifier nhãn MATCH

Mục tiêu: nâng balanced accuracy từ **54.5%** (mốc hiện tại, đo trên tập test chia theo CV) lên **khoảng 65–70%**, vẫn rẻ, nhanh và có xác suất để làm điểm match.

Không đặt mục tiêu cao hơn: nhãn của dataset khá nhiễu, và dataset chỉ có 643 CV khác nhau.

## 1. Hiện trạng và vấn đề

Mô hình hiện tại là TF-IDF + logistic regression, viết bằng numpy (`backend/app/match_clf.py`, `training/train_classifier.py`). Features gồm `R*J`, `R`, `J`, cosine, tỉ lệ từ trùng và độ dài.

| Vấn đề | Chi tiết |
|---|---|
| Rò rỉ dữ liệu | `data/prepare_ml_data.py` chia ngẫu nhiên, cùng một CV nằm ở cả train và test. Kết quả 69.7% là ảo, chia theo CV chỉ còn 54.5% |
| Dataset nhỏ thật sự | 8000 cặp nhưng chỉ có 643 CV và 351 JD. Có 137 CV chỉ mang đúng một nhãn, nên features `R`, `J` dễ khiến mô hình nhớ từng CV |
| Tiêu đề dính liền | 630/643 CV bị dính tiêu đề vào nội dung (`SkillsJava`, `SummaryArdent`), sinh ra token sai và làm mất skill |
| Ký tự lạ | `\xa0`, `​`, `–`, `•`… |
| Trùng lặp | 7 dòng trùng, trong đó 6 cặp có nhãn mâu thuẫn |
| Dữ liệu LLM chưa đủ | `data/train.jsonl` mới có 73/600 mẫu, toàn bộ là Good Fit |
| Giới hạn của TF-IDF | Chỉ nhìn thấy từ trùng nhau. Recall của No Fit chỉ 42%: CV và JD cùng ngành trùng nhiều từ nên bị đoán thành Potential Fit |

## 2. Kiến trúc đề xuất

```
CV  ──► [LLM trích xuất 1 lần/tài liệu, cache] ──► thông tin có cấu trúc
JD  ──► [LLM trích xuất 1 lần/tài liệu, cache] ──► thông tin có cấu trúc
CV, JD ──► [embedding bge-small, chạy local] ──► vector
                     ▼
        22 features so sánh cặp
                     ▼
        Logistic regression (so với LightGBM)
                     ▼
        nhãn + xác suất ──► LLM chỉ giải thích (giữ như hiện tại)
```

Lý do chọn kiến trúc này:
- Chỉ cần khoảng 994 lần gọi LLM (643 CV + 351 JD), không phải 8000. Khi chạy thật, mỗi tài liệu chỉ trích xuất một lần.
- Các features như "thiếu skill bắt buộc" hay "thiếu số năm kinh nghiệm" phân biệt được No Fit với Potential Fit, điều mà TF-IDF không làm được.
- Khoảng 22 features có ý nghĩa nên ít overfit với 643 CV, và mô hình không thể nhớ từng CV.
- Giải thích được. Danh sách skill khớp và skill thiếu có sẵn từ bước trích xuất, LLM chỉ cần diễn đạt lại.
- Bước phân loại chỉ mất vài ms.

Các phương án không chọn:

| Phương án | Lý do |
|---|---|
| TF-IDF + LogReg (hiện tại) | Đã chạm trần ở khoảng 55% |
| LLM trực tiếp quyết định nhãn | Đắt, chậm, không ổn định, chưa chắc chính xác hơn |
| Fine-tune cross-encoder | 643 CV quá ít nên dễ overfit, cần GPU, khó giải thích. Chỉ để làm mốc so sánh về sau |
| Fine-tune LLM để phân loại | Tốn công nhất, dữ liệu chưa đủ |

## 3. Tạo dữ liệu cho features

Dataset gốc (`cnamuangtoun/resume-job-description-fit`) chỉ có `resume_text`, `job_description_text`, `label`. Mọi features đều phải tự tạo từ văn bản.

### 3.1. Làm sạch
- Tách tiêu đề dính liền với nội dung (`SkillsJava` thành `Skills Java`).
- Chuẩn hoá `\xa0`, `​` và các ký tự tương tự thành khoảng trắng.
- Bỏ các dòng trùng và các cặp mâu thuẫn nhãn, còn khoảng 7990 cặp.
- Đặt phần làm sạch trong code dùng chung giữa script train và backend.

### 3.2. LLM trích xuất có cấu trúc
Chạy một lần cho mỗi tài liệu, ép trả về JSON theo schema:

```
CV: { skills: [...], positions: [{title, start_year, end_year}], seniority: 0-4,
      domain: str, education: 0-4 }
JD: { required_skills: [...], nice_skills: [...], min_years: số|null, seniority: 0-4,
      domain: str, min_education: 0-4|null, title: str }
```

Quy ước:
- seniority: 0 = intern, 1 = junior, 2 = mid, 3 = senior, 4 = lead/manager
- education: 0 = không yêu cầu hoặc không có, 1 = trung cấp, 2 = cử nhân, 3 = thạc sĩ, 4 = tiến sĩ

Nguyên tắc:
- `years_exp` **tính bằng code** từ danh sách `positions`, không để LLM tự cộng. "Present" thì lấy năm của dataset làm năm kết thúc.
- Cấp bậc và học vấn chọn trong danh sách cố định (enum). Thiếu thông tin thì trả `null`, không bịa.
- Cache theo hash văn bản vào `data/extracted/cv.jsonl` và `data/extracted/jd.jsonl`. Gặp lỗi 429 thì chạy tiếp từ chỗ dừng.
- Chi phí ước lượng: khoảng 1.5 triệu token, dưới $1 với gpt-oss-120b trên Groq. Vướng mắc chính là giới hạn rate.

**Kiểm tra chất lượng trước khi chạy hết:** chạy thử trên 20 CV và 20 JD, tự đọc và so với văn bản gốc (skill có thiếu hay bịa không, số năm có đúng không), sửa prompt cho tới khi đạt rồi mới chạy toàn bộ.

### 3.3. Chuẩn hoá skill
- Chuyển về chữ thường, bỏ dấu câu, dùng từ điển đồng nghĩa khoảng 100–200 mục (`js` → `javascript`, `ml` → `machine learning`).
- Hai skill được coi là khớp nếu trùng chính xác, hoặc cosine embedding giữa hai tên skill ≥ 0.8.

### 3.4. Embedding
- Model `bge-small` (hoặc `all-MiniLM-L6-v2`), chạy trên CPU.
- Embedding cho: toàn văn CV và JD, từng skill khác nhau, title, domain. Cache vào `.npy`.

### 3.5. Ghép bảng features
Một script đọc các cache, tính 22 features cho mỗi cặp, rồi lưu vào `data/features.parquet` (gồm key, 22 features, label, resume_id).

## 4. Danh sách features (22)

### A. Skill
| # | Feature | Cách tính |
|---|---|---|
| 1 | `req_cover` | số skill bắt buộc có trong CV ÷ tổng số skill bắt buộc |
| 2 | `req_missing` | số skill bắt buộc mà CV thiếu |
| 3 | `nice_cover` | số skill nice-to-have có trong CV ÷ tổng số skill nice-to-have |
| 4 | `n_req` | tổng số skill bắt buộc của JD |
| 5 | `cv_n_skills` | log(1 + số skill của CV) |
| 6 | `skill_jaccard` | Jaccard giữa skill của CV và toàn bộ skill của JD |
| 7 | `req_cover_soft` | trung bình, trên từng skill bắt buộc, của cosine lớn nhất với một skill trong CV |
| 8 | `all_req_met` | 1 nếu CV có đủ mọi skill bắt buộc |

### B. Kinh nghiệm và cấp bậc
| # | Feature | Cách tính |
|---|---|---|
| 9 | `years_gap` | years_exp − min_years, cắt trong [−10, 10] (0 nếu JD không yêu cầu) |
| 10 | `years_short` | 1 nếu years_exp < min_years |
| 11 | `has_min_years` | 1 nếu JD có yêu cầu số năm |
| 12 | `seniority_gap` | seniority của CV − seniority của JD |
| 13 | `over_qualified` | 1 nếu chênh lệch seniority ≥ 2 |
| 14 | `title_sim` | cosine embedding giữa title của JD và title gần nhất trong CV |

### C. Ngành và học vấn
| # | Feature | Cách tính |
|---|---|---|
| 15 | `domain_sim` | cosine embedding giữa domain của CV và domain của JD |
| 16 | `edu_gap` | education của CV − min_education (0 nếu JD không yêu cầu) |
| 17 | `edu_short` | 1 nếu education của CV < min_education |

### D. Tương đồng toàn văn
| # | Feature | Cách tính |
|---|---|---|
| 18 | `emb_cos_full` | cosine embedding giữa toàn văn CV và toàn văn JD |
| 19 | `emb_cos_skills` | cosine giữa embedding skill của CV và embedding skill bắt buộc của JD |
| 20 | `tfidf_cos` | cosine TF-IDF (giữ từ mô hình cũ để làm mốc) |
| 21 | `jd_len` | log của số từ trong JD |
| 22 | `cv_len` | log của số từ trong CV |

Không đưa vào:
- Vector TF-IDF hoặc embedding thô của từng bên (`R`, `J`, `e_cv`, `e_jd`), vì mô hình sẽ nhớ từng CV thay vì học độ khớp.
- Tên công ty, địa điểm, lương.

Các ngưỡng (0.8, ±10 năm) là giá trị khởi đầu, sẽ chỉnh trên tập validation.

## 5. Chia dữ liệu

Chia **một lần, theo CV** (không CV nào nằm ở hai tập), phân tầng theo nhãn:

| Tập | Số CV | Số cặp (ước lượng) | Dùng để |
|---|---|---|---|
| Train | khoảng 450 (70%) | khoảng 5600 | Train mô hình |
| Validation | khoảng 96 (15%) | khoảng 1200 | So sánh mô hình, tune tham số, chọn features |
| Test | khoảng 97 (15%) | khoảng 1200 | Đo **một lần** khi đã chốt mô hình |

- Không dùng k-fold. Vì chỉ có một con số, chênh lệch dưới khoảng 2–3 điểm phần trăm giữa hai mô hình được coi là không khác nhau, và khi đó chọn mô hình đơn giản hơn.
- Model chạy thật train lại trên toàn bộ khoảng 7990 cặp. Con số hiệu năng lấy từ tập test.
- Tập con 60 mẫu cân bằng dùng để so với LLM được lấy từ trong tập test.
- Lưu ý: JD vẫn có thể xuất hiện ở cả train và test. Với features dạng so sánh cặp thì ảnh hưởng nhỏ.

## 6. Mô hình và đầu ra

- Bắt đầu với **logistic regression**, so với **LightGBM** trên tập validation. Chỉ chuyển sang LightGBM nếu thắng rõ ràng.
- Đầu ra: nhãn (argmax), xác suất 3 nhãn, điểm `100·P(Good) + 50·P(Potential)`.
- Đo **calibration** trên tập validation (reliability diagram, ECE), hiệu chỉnh bằng temperature scaling hoặc isotonic nếu cần. Chưa hiệu chỉnh thì điểm chỉ nên dùng để xếp hạng, không đọc như "xác suất phù hợp".
- Xem hệ số hoặc feature importance, bỏ những features không đóng góp.
- LLM vẫn chỉ giải thích, dùng sẵn danh sách skill khớp và skill thiếu từ bước trích xuất.

## 7. Chỉ số đánh giá

| Chỉ số | Mốc hiện tại (test 300 mẫu, chia theo CV) |
|---|---|
| Balanced accuracy | 54.5% |
| Macro-F1 | 0.504 |
| Lỗi nặng (nhầm giữa Good Fit và No Fit) | 13.7% |
| Recall No Fit | 42% |

## 8. Thứ tự thực hiện

| Bước | Việc | Tốn quota API? |
|---|---|---|
| 1 | Làm sạch dữ liệu, chia train/val/test theo CV, đo lại mốc với mô hình hiện tại | Không |
| 2 | Thử nhanh không cần LLM: embedding + skill dò bằng danh sách (ESCO/O*NET hoặc gom từ JD) + số năm bằng regex + cấp bậc bằng từ khoá, rồi chạy LogReg | Không |
| 3 | Nếu bước 2 có triển vọng: viết prompt trích xuất, thử trên 20 CV + 20 JD, chạy toàn bộ, đủ 22 features, so LogReg với LightGBM | Có, khoảng 1000 lần gọi |
| 4 | Đo trên tập test, calibration, cập nhật backend (code trích xuất và tính features dùng chung giữa train và backend) | Không |

Song song: chạy tiếp `data/prepare_llm_data.py` (không kèm `--fresh`) cho đủ 600 mẫu giải thích cân bằng.

Ở bước 3, chạy cả bản không dùng LLM của bước 2 để biết phần trích xuất bằng LLM đóng góp thêm bao nhiêu.
