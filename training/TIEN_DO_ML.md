# Tiến độ: classifier ML cho Match

Kế hoạch: [de_xuat_classifier.md](de_xuat_classifier.md). Dữ liệu và cách chia dùng chung với LLM: [HUONG_DAN_CHIA_DATA.md](HUONG_DAN_CHIA_DATA.md).

Cập nhật: 12/12/2026

## Tổng quan

| Bước | Việc | Trạng thái |
|---|---|---|
| 1 | Dữ liệu sạch, bỏ trùng, chia theo CV 70/15/15 | ✅ Xong |
| 2 | Features không cần LLM (19 features) | ✅ Xong |
| 3 | LLM trích xuất CV/JD, đủ 22 features | ⏳ Chưa làm |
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

## Bước 3: LLM trích xuất (việc tiếp theo)

- Viết prompt trích xuất theo schema trong đề xuất (mục 3.2). Chạy thử trên 20 CV + 20 JD, đọc kết quả và sửa prompt cho tới khi đạt.
- Chạy toàn bộ: 643 CV + 351 JD, khoảng 1000 lần gọi. Cache theo hash vào `data/extracted/`.
- Thêm các features từ dữ liệu trích xuất vào `match_features.py`, cho đủ 22 features.
- **Đang vướng:** quota miễn phí trong ngày của Gemini và Groq đều đã hết (cũng đang dùng để tạo dữ liệu LLM fine-tune).

## Vấn đề cần kiểm tra trước khi train

- **Có thể rò rỉ qua JD:** dữ liệu chia theo CV nên cùng một JD vẫn nằm ở cả train, val và test.
  Model cũ có vector TF-IDF riêng của JD, nên có thể đã học thuộc "JD này thường mang nhãn gì". Điều này có thể làm mốc 54.6% cao hơn thực tế.
  Cần đo một baseline chỉ dựa trên JD để biết mức ảnh hưởng.

## Môi trường

- Windows chặn DLL của scikit-learn và fastembed (Application Control), nên không dùng được hai thư viện này.
- Embedding chạy bằng `onnxruntime` + `tokenizers` (model `BAAI/bge-small-en-v1.5`, file ONNX từ Hugging Face).
- Khi train: LogReg tự viết bằng numpy. LightGBM chưa cài; cần thử xem có bị chặn như scikit-learn không.
