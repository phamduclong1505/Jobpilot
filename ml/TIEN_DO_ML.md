# Tiến độ ML (14/12/2026)

| Bước | Trạng thái |
|---|---|
| Dữ liệu, features | ✅ |
| Train RF lần đầu | ✅ val: balanced acc **66.7%**, AUC 0.712, recall Fit/No Fit 63%/70% |
| Đưa vào backend | ⏸ app vẫn dùng LLM ra nhãn |

Tham số chọn: 256 lá, 5 mẫu/lá, colsample 0.75 (nằm ở rìa grid).

**Tiếp theo:** mở rộng grid + CV theo nhóm CV, rồi `python ml/train.py --test`.
