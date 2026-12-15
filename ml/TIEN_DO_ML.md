# Tiến độ ML (14/12/2026)

| Bước | Trạng thái |
|---|---|
| Dữ liệu, features | ✅ |
| Train RF, grid 36 bộ | ✅ val: balanced acc **66.7%**, AUC 0.716, recall Fit/No Fit 64%/70% |
| Đưa vào backend | ⏸ app vẫn dùng LLM ra nhãn |

## Kết quả train (val)

Chạy bằng `python ml/train.py`, các chỉ số tính trên tập val (nhãn Fit / No Fit, ngưỡng P(Fit) ≥ 0.5).
Tham số chọn: 1024 lá, 2 mẫu/lá, colsample 0.6. Model lưu là bản train lại trên train+val (6868 mẫu).

| Balanced acc | AUC | Recall Fit / No Fit |
|---|---|---|
| 66.7% | 0.716 | 64% / 70% |

Đoán bừa: 50%. Mọi bộ tham số tốt đều quanh 66–67% → giới hạn nằm ở features, không ở tham số.

Số trên đo bằng bản LightGBM (`boosting_type="rf"`); `train.py` đã chuyển sang `RandomForestClassifier`
của scikit-learn nhưng chưa train lại, nên cần chạy lại để cập nhật bảng này (kèm macro-F1, độ quan trọng feature).

## Kết quả test

Chưa đo. Chạy `python ml/train.py --test` 1 lần khi đã chốt model.

**Tiếp theo:** cải thiện features, rồi `python ml/train.py --test` (1 lần, khi đã chốt model).
