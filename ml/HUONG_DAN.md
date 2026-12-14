# Đề xuất: làm lại classifier nhãn MATCH

Mục tiêu: nâng balanced accuracy từ **54.6%** (mốc của mô hình cũ, đo trên tập test chung 1119 cặp) lên **khoảng 65–70%**, vẫn rẻ, nhanh và có xác suất để làm điểm match.

Không đặt mục tiêu cao hơn: nhãn của dataset khá nhiễu, và dataset chỉ có 643 CV khác nhau.

Tiến độ: [TIEN_DO_ML.md](TIEN_DO_ML.md).

## Dữ liệu: `ml/prepare_data.py`

```
python ml/prepare_data.py     # không gọi API, khoảng 1 phút
```

Output (không vào git, sinh lại được): `ml/data/train.jsonl`, `val.jsonl`, `test.jsonl`; mỗi dòng `{key, resume, jd, label}`.

### Nguồn dữ liệu

| | |
|---|---|
| Dataset | `cnamuangtoun/resume-job-description-fit` (Hugging Face) |
| Cột | `resume_text`, `job_description_text`, `label` |
| Quy mô | 8000 cặp CV–JD, nhưng chỉ có **643 CV** và **351 JD** khác nhau |
| Nhãn | 3 lớp, khoảng 50% `No Fit`, 25% `Potential Fit`, 25% `Good Fit` |

Vì mỗi CV xuất hiện trong nhiều cặp, số mẫu thực sự độc lập chỉ gần với 643. Điều này quyết định cách chia ở mục 4.

### Làm sạch văn bản

Áp dụng giống nhau cho CV và JD, cho cả hai model, lúc train và lúc chạy thật:

1. Chuẩn hoá Unicode (NFKC), đổi ký tự lạ về ký tự thường: `\xa0`, ký tự zero-width, các loại gạch nối
   và ngoặc kép đặc biệt, dấu chấm đầu dòng `•`.
2. **Tách tiêu đề dính liền nội dung**: trong dữ liệu gốc, 630/643 CV có kiểu `SkillsJava`,
   `Professional SummaryArdent`. Sau khi tách: `Skills` xuống dòng rồi tới `Java`.
   Danh sách tiêu đề cố định nằm trong code (`HEADERS`).
3. Gộp khoảng trắng thừa và dòng trống thừa.

Kết quả kiểm tra: còn 1/643 CV dính tiêu đề, không còn ký tự lạ.

### Bỏ trùng

- Các cặp CV–JD giống nhau sau khi làm sạch được gộp lại, chỉ giữ một.
- Cặp trùng nhưng **mâu thuẫn nhãn** thì bỏ hết, vì không biết nhãn nào đúng.

Kết quả: 8000 → **7987 cặp** (bỏ 1 dòng trùng và 6 cặp mâu thuẫn nhãn).

### Chia train / val / test theo CV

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

### Khoá mẫu (`key`)

Mỗi cặp có `key` = 16 ký tự đầu của sha1(`CV gốc` + `\x00` + `JD gốc`), tính trên **văn bản chưa làm sạch**.

- Key không đổi khi sửa cách làm sạch, nên đáp án teacher đã tạo cho LLM vẫn dùng lại được.
- Dùng key để kiểm tra một mẫu nằm ở tập nào, và để ghép kết quả giữa các model.

### Liên quan tới LLM fine-tune

`llm/prepare_data.py` có hàm chia riêng, hiện chia CV giống hệt (cùng seed 42, 70/15/15). Nếu hai bên đổi khác nhau thì một CV có thể ở train bên này nhưng ở test bên kia: khi đó đừng dùng test của bên này để đánh giá model bên kia.

## 1. Hiện trạng và vấn đề

Mô hình cũ là TF-IDF + logistic regression (features `R*J`, `R`, `J`, cosine, tỉ lệ từ trùng, độ dài). **Đã bỏ khỏi repo**; trong lúc chưa có classifier mới, app gọi LLM một lần để ra cả nhãn lẫn giải thích. Các vấn đề dưới đây là lý do bỏ mô hình cũ.

| Vấn đề | Chi tiết |
|---|---|
| Nhớ từng CV | Có 137 CV chỉ mang đúng một nhãn, nên features `R`, `J` (vector của từng bên) khiến mô hình nhớ CV thay vì học độ khớp |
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
| TF-IDF + LogReg (mô hình cũ, đã bỏ) | Đã chạm trần ở khoảng 55% |
| LLM trực tiếp quyết định nhãn | Đắt, chậm, không ổn định, chưa chắc chính xác hơn |
| Fine-tune cross-encoder | 643 CV quá ít nên dễ overfit, cần GPU, khó giải thích. Chỉ để làm mốc so sánh về sau |
| Fine-tune LLM để phân loại | Tốn công nhất, dữ liệu chưa đủ |

## 3. Tạo dữ liệu cho features

Dataset chỉ có văn bản CV, JD và nhãn, nên mọi features đều phải tự tạo. Đầu vào là `ml/data/{train,val,test}.jsonl` đã làm sạch (xem hướng dẫn chung).

### 3.1. Làm sạch lúc chạy thật
- `clean_text` nằm ở `backend/app/text_clean.py`, dùng chung cho script tạo dữ liệu và `backend/app/match.py`, nên lúc train và lúc chạy thật model thấy cùng một kiểu văn bản. Code trích xuất và tính features sau này cũng phải đặt ở chỗ dùng chung như vậy.

### 3.2. LLM trích xuất có cấu trúc
Chạy một lần cho mỗi tài liệu, ép trả về JSON theo schema:

```
CV: { skills: [...], positions: [{title, start_year, end_year, is_current}], seniority: 0-4,
      domain: str, education: 0-4, stated_years: số|null }
JD: { required_skills: [...], nice_skills: [...], min_years: số|null, seniority: 0-4,
      domain: str, min_education: 0-4|null, title: str }
```

Quy ước:
- seniority: 0 = intern, 1 = junior, 2 = mid, 3 = senior, 4 = lead/manager
- education: 0 = không yêu cầu hoặc không có, 1 = trung cấp, 2 = cử nhân, 3 = thạc sĩ, 4 = tiến sĩ

Nguyên tắc:
- `years_exp` **tính bằng code** từ danh sách `positions`, không để LLM tự cộng. "Present" thì lấy năm lớn nhất xuất hiện trong CV làm năm kết thúc.
- Dataset đã cắt năm ở nhiều ngày tháng (vd `01/1toCurrent`). Prompt bắt LLM trả `null` cho những năm này, không được đoán.
  Vì vậy có thêm `stated_years` (số năm CV tự ghi, vd "12+ years of experience"), và `years_exp` = max(số năm tính từ `positions`, `stated_years`).
- Code: `backend/app/extract.py` (schema, prompt, `years_exp`; dùng chung với backend). Script: `ml/extract_docs.py`
  (`--limit 20` để chạy thử, `--review` để in kết quả cạnh văn bản gốc, `--model` để chọn model). Mỗi dòng cache ghi tên model đã dùng.
- Cấp bậc và học vấn chọn trong danh sách cố định (enum). Thiếu thông tin thì trả `null`, không bịa.
- Cache theo hash văn bản vào `ml/data/extracted/cv.jsonl` và `ml/data/extracted/jd.jsonl`. Gặp lỗi 429 thì chạy tiếp từ chỗ dừng.
- Chi phí ước lượng: khoảng 1.5 triệu token, dưới $1 với gpt-oss-120b trên Groq. Vướng mắc chính là giới hạn rate.

**Kiểm tra chất lượng trước khi chạy hết:** chạy thử trên 20 CV và 20 JD, tự đọc và so với văn bản gốc (skill có thiếu hay bịa không, số năm có đúng không), sửa prompt cho tới khi đạt rồi mới chạy toàn bộ.

### 3.3. Chuẩn hoá skill
- Chuyển về chữ thường, bỏ dấu câu, dùng từ điển đồng nghĩa khoảng 100–200 mục (`js` → `javascript`, `ml` → `machine learning`).
- Hai skill được coi là khớp nếu trùng chính xác, hoặc cosine embedding giữa hai tên skill ≥ 0.8.

### 3.4. Embedding
- Model `bge-small` (hoặc `all-MiniLM-L6-v2`), chạy trên CPU.
- Embedding cho: toàn văn CV và JD, từng skill khác nhau, title, domain. Cache vào `.npy`.

### 3.5. Ghép bảng features
Một script đọc các cache, tính 22 features cho mỗi cặp, rồi lưu vào `ml/data/features.parquet` (gồm key, 22 features, label, resume_id).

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
| 20 | `tfidf_cos` | cosine TF-IDF giữa CV và JD |
| 21 | `jd_len` | log của số từ trong JD |
| 22 | `cv_len` | log của số từ trong CV |

Không đưa vào:
- Vector TF-IDF hoặc embedding thô của từng bên (`R`, `J`, `e_cv`, `e_jd`), vì mô hình sẽ nhớ từng CV thay vì học độ khớp.
- Tên công ty, địa điểm, lương.

Các ngưỡng (0.8, ±10 năm) là giá trị khởi đầu, sẽ chỉnh trên tập validation.

## 5. Dùng các tập dữ liệu

Cách chia: xem mục Dữ liệu ở trên. Phần riêng của classifier:

- **val** dùng để so sánh mô hình, chỉnh tham số, chọn features và các ngưỡng (0.8, ±10 năm).
- **test** chỉ đo một lần khi đã chốt mô hình.
- Model chạy thật train lại trên toàn bộ 7987 cặp. Con số hiệu năng lấy từ tập test.
- Tập con 60 mẫu cân bằng dùng để so với LLM được lấy từ trong tập test.

## 6. Mô hình và đầu ra

- Bắt đầu với **logistic regression**, so với **LightGBM** trên tập validation. Chỉ chuyển sang LightGBM nếu thắng rõ ràng.
- Đầu ra: nhãn (argmax), xác suất 3 nhãn, điểm `100·P(Good) + 50·P(Potential)`.
- Đo **calibration** trên tập validation (reliability diagram, ECE), hiệu chỉnh bằng temperature scaling hoặc isotonic nếu cần. Chưa hiệu chỉnh thì điểm chỉ nên dùng để xếp hạng, không đọc như "xác suất phù hợp".
- Xem hệ số hoặc feature importance, bỏ những features không đóng góp.
- LLM vẫn chỉ giải thích, dùng sẵn danh sách skill khớp và skill thiếu từ bước trích xuất.

## 7. Chỉ số đánh giá

Mốc của mô hình cũ (TF-IDF + LogReg, L2 = 0.001 chọn trên val; đã bỏ khỏi repo), đo trên tập test chung (1119 cặp, 97 CV).
Mô hình mới phải vượt mốc này.

| Chỉ số | Mốc |
|---|---|
| Balanced accuracy | 54.6% (val: 67.2%) |
| Macro-F1 | 0.548 |
| Lỗi nặng (nhầm giữa Good Fit và No Fit) | 15.0% |
| Recall Good / Potential / No Fit | 52% / 49% / 63% |

Val và test chênh nhau khoảng 12 điểm dù cùng 97 CV mỗi tập: với ít CV như vậy, kết quả dao động nhiều
theo việc CV nào rơi vào tập nào. Đây là lý do coi chênh lệch dưới 2–3 điểm là không khác nhau.

## 8. Thứ tự thực hiện

| Bước | Việc | Tốn quota API? |
|---|---|---|
| 1 | ✅ Dữ liệu mới (`ml/data/`), đo mốc của mô hình cũ rồi bỏ mô hình cũ, backend làm sạch văn bản giống lúc train | Không |
| 2 | Features không cần LLM: embedding câu (bge-small), skill dò bằng danh sách gom từ CV tập train, số năm bằng regex, cấp bậc và học vấn bằng từ khoá. **Đã có** (19 features, `backend/app/match_features.py`, tạo bằng `ml/build_features.py` → `ml/data/features/`). Chưa train model | Không |
| 3 | Viết prompt trích xuất, thử trên 20 CV + 20 JD, chạy toàn bộ, đủ 22 features, so LogReg với LightGBM | Có, khoảng 1000 lần gọi |
| 4 | Đo trên tập test, calibration, cập nhật backend (code trích xuất và tính features dùng chung giữa train và backend) | Không |

Chỉ train và so sánh model khi bộ features đã đủ (sau bước 3). Khi đó so thêm bản chỉ dùng features của bước 2 để biết phần trích xuất bằng LLM đóng góp thêm bao nhiêu.
