# Tiến độ: classifier ML cho Match

Kế hoạch: [HUONG_DAN_ML.md](HUONG_DAN_ML.md). Dữ liệu và cách chia dùng chung với LLM: [HUONG_DAN_CHIA_DATA.md](HUONG_DAN_CHIA_DATA.md).

Cập nhật: 13/12/2026

## Tổng quan

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Dữ liệu sạch, bỏ trùng, chia theo CV 70/15/15 | ✅ Xong |
| 2 | Features không cần LLM (19 features) | ✅ Xong |
| 3 | LLM trích xuất CV/JD, đủ 22 features | ⏳ Đang làm: trích xuất 477/994 tài liệu |
| — | Train và chọn model (LogReg so với LightGBM) | ⏸ Chờ bước 3 |
| 4 | Calibration, đo trên test, đưa vào backend | ⏸ Chờ |

**Nguyên tắc:** chỉ train và chọn model khi bộ features đã đủ (sau bước 3). Hiện chưa có model ML nào.

## Bước 1: dữ liệu (xong)

- Script: `data/prepare_ml_data.py`. Logic làm sạch: `backend/app/text_clean.py` (dùng chung với backend).
- Output: `data/ml/{train,val,test}.jsonl`, không vào git.
- 8000 cặp gốc → 7987 cặp (bỏ 1 dòng trùng, 6 cặp mâu thuẫn nhãn).

| Tập | Số CV | Số cặp |
|---|---|---|
| train | 449 | 5578 |
| val | 97 | 1290 |
| test | 97 | 1119 |

- Model cũ (TF-IDF + LogReg) đã đo mốc rồi **xoá khỏi repo**.
  Mốc trên test: balanced accuracy **54.6%**, macro-F1 0.548, lỗi nặng 15.0%. Model mới phải vượt mốc này.
- Trong lúc chưa có classifier, app gọi LLM một lần để ra cả nhãn lẫn giải thích (`backend/app/match.py`).

## Bước 2: features không cần LLM (xong)

- Logic: `backend/app/match_features.py` (dùng chung với backend để lúc chạy thật tính giống lúc train).
- Script: `data/build_ml_features.py` (chỉ tạo features, không train).
- Output: `data/features/{train,val,test}.csv` (key, label, 19 features), không vào git.
- Cache embedding: `data/cache/emb_bge_small.npz` (khoảng 32.500 câu). Lần đầu mất khoảng 10 phút, sau đó khoảng 35 giây.

| Nhóm | Features |
|---|---|
| Ngữ nghĩa (bge-small) | `emb_cos_full`, `sent_cover_mean`, `sent_cover_p25`, `sent_cover_frac` |
| Skill (danh sách 937 cụm gom từ mục Skills của CV tập train) | `skill_cover`, `skill_missing`, `jd_n_skills`, `skill_jaccard` |
| Kinh nghiệm, cấp bậc, học vấn (regex, từ khoá) | `cv_years`, `has_min_years`, `years_gap`, `years_short`, `seniority_gap`, `over_qualified`, `edu_gap`, `edu_short` |
| Từ vựng, độ dài | `word_overlap`, `cv_len`, `jd_len` |

Kiểm tra nhanh trên dữ liệu:
- Số năm kinh nghiệm của CV: trung vị 7.5 năm; 13/643 CV không đọc được năm nào.
- JD có yêu cầu số năm: 234/347 JD.

Hạn chế đã biết:
- Danh sách skill còn nhiễu, có cả từ chung chung như "https", "fax", "basis". Bước 3 sẽ thay bằng skill do LLM trích xuất.
- Cấp bậc và học vấn dò bằng từ khoá nên chỉ ở mức thô.

## Bước 3: LLM trích xuất (đang làm)

- Code: `backend/app/extract.py` (schema, prompt, cách tính `years_exp`). Script: `data/extract_docs.py`.
- Cache: `data/extracted/{cv,jd}.jsonl` theo hash văn bản, không vào git. **Nên sao lưu**; mất là phải gọi API lại.
- Chạy thử 20 CV + 20 JD (Gemini) và đọc lại kết quả:
  - Skill, học vấn, `min_years` của JD đều đúng (vd "0-2 years" thành 0, "4-year accounting degree" thành cử nhân).
  - Đã sửa một lỗi: dataset cắt năm ở nhiều ngày tháng (`01/1toCurrent`), nên có CV ghi "12+ years" mà bị tính 0 năm, và LLM từng tự bịa năm.
    Prompt giờ bắt LLM trả `null` cho năm bị cắt, và có thêm `stated_years`. Sau khi sửa, 20/20 CV không còn năm bịa.
  - Số năm tính được khớp với cách dùng regex của bước 2 (lệch vài năm), riêng các CV bị cắt năm thì nay ra đúng.

| Loại | Gemini | Groq | Đã xong | Còn lại |
|---|---|---|---|---|
| CV | 416 | 41 | 457/643 | 186 |
| JD | 20 | 0 | 20/351 | 331 |

- **Đang dừng:** cả hai model đều hết quota ngày 13/12.
  - Gemini 2.5 Flash: làm được khoảng 400 tài liệu/ngày; quota reset khoảng 15:00 giờ Việt Nam.
  - Groq gpt-oss-120b: giới hạn 200.000 token/ngày, chỉ được khoảng 40 tài liệu/ngày.
- Chạy tiếp (tự bỏ qua tài liệu đã có; dùng Groq khi Gemini hết quota):

```
python data/extract_docs.py                        # Gemini (mặc định)
python data/extract_docs.py --model groq-gpt-oss --sleep 2
```

- **Cần kiểm tra vì trộn hai model:** so thử trên 5 CV, số năm của Gemini và Groq khớp hoàn toàn, nhưng skill chỉ trùng 36–62% (Jaccard),
  và Groq chấm seniority thấp hơn 1 bậc ở 3/5 CV. Trước khi train cần đo xem features có lệch theo model không
  (vd so phân bố `seniority`, số skill giữa hai nhóm). Nếu lệch thì chạy lại phần của Groq bằng Gemini.
- Việc tiếp theo, sau khi trích xuất xong: thêm features từ dữ liệu trích xuất vào `match_features.py` cho đủ 22 features (mục 4 của hướng dẫn).

## Vấn đề cần kiểm tra trước khi train

- **Có thể rò rỉ qua JD:** dữ liệu chia theo CV nên cùng một JD vẫn nằm ở cả train, val và test.
  Model cũ có vector TF-IDF riêng của JD, nên có thể đã học thuộc "JD này thường mang nhãn gì". Điều này có thể làm mốc 54.6% cao hơn thực tế.
  Cần đo một baseline chỉ dựa trên JD để biết mức ảnh hưởng.

## Môi trường

- Windows chặn DLL của scikit-learn và fastembed (Application Control), nên không dùng được hai thư viện này.
- Embedding chạy bằng `onnxruntime` + `tokenizers` (model `BAAI/bge-small-en-v1.5`, file ONNX từ Hugging Face).
- Khi train: LogReg tự viết bằng numpy. LightGBM chưa cài; cần thử xem có bị chặn như scikit-learn không.
