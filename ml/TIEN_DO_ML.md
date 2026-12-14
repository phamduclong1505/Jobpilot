# Tiến độ: classifier MATCH

Cách làm: [HUONG_DAN.md](HUONG_DAN.md). Cập nhật: 14/12/2026

| Bước | Trạng thái |
|---|---|
| 1. Dữ liệu (7987 cặp, chia theo CV) | ✅ Xong |
| 2. 8 features offline | ✅ Xong |
| 3. Train LightGBM nhị phân (Fit / No Fit) | ✅ Xong lần đầu |
| 4. Đưa vào backend | ⏸ Chưa làm. Hiện app vẫn gọi LLM để ra nhãn (`backend/app/match.py`) |

## Kết quả train (val)

Tham số được chọn: `num_leaves` 8, `learning_rate` 0.1, `min_child_samples` 100, `colsample_bytree` 0.7, 52 cây.

| Balanced acc | Macro-F1 | AUC | Recall Fit / No Fit |
|---|---|---|---|
| 64.3% | 0.641 | 0.690 | 60% / 69% |

Đoán bừa: 50%. Trên JD chưa từng thấy (chia các JD của tập train làm 2 nhóm, train nhóm này đo nhóm kia): khoảng 66%,
nên model không dựa vào việc nhớ JD.

Độ quan trọng (gain): `years_gap` 27.0%, `cv_years` 19.2%, `skill_jaccard` 16.8%, `emb_cos_full` 13.1%,
`skill_cover` 11.9%, `sent_cover_mean` 7.3%, `word_overlap` 3.5%, `sent_cover_frac` 1.3%.

## Ghi chú

- Máy dev Windows chặn DLL của scikit-learn: `ml/train.py` (kiểu scikit-learn) chạy ở máy khác. Kết quả trên đo bằng bản API gốc `lgb.train`, cùng tham số.
  Model `lgbm.txt` đọc bằng `lgb.Booster`, không cần scikit-learn.
- Embedding chạy bằng `onnxruntime` + `tokenizers` (không dùng fastembed, cũng bị chặn).
