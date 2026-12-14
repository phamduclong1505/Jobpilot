# Tiến độ ML (14/12/2026)

| Bước | Trạng thái |
|---|---|
| Dữ liệu, features | ✅ |
| Train RF, grid 36 bộ | ✅ val: balanced acc **66.7%**, AUC 0.716, recall Fit/No Fit 64%/70% |
| Đưa vào backend | ⏸ app vẫn dùng LLM ra nhãn |

Tham số chọn: 1024 lá, 2 mẫu/lá, colsample 0.6. Model lưu là bản train lại trên train+val (6868 mẫu).
Mọi bộ tham số tốt đều quanh 66–67% → giới hạn nằm ở features, không ở tham số.

**Tiếp theo:** cải thiện features, rồi `python ml/train.py --test` (1 lần, khi đã chốt model).
