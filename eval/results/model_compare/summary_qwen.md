Tập con của tập test chung (1119 mẫu, 97 CV; ml/HUONG_DAN.md): 60 mẫu (20 Good Fit, 20 Potential Fit, 20 No Fit).
Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%. Lỗi nặng = nhầm giữa Good Fit và No Fit.

| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|---|
| _baseline: luôn đoán "No Fit"_ | 60 | 33.3% | 0.167 | 33.3% | 33.3% | - | - | - |
| _baseline: đoán ngẫu nhiên_ | 60 | 35.0% | 0.346 | 35.0% | 23.3% | - | - | - |
| LightGBM (ML, 12 features) | 60 | 71.7% | 0.708 | 71.7% | 6.7% | - | 0.00 | 0.000 |
| groq-qwen3 | 60 | 36.7% | 0.272 | 36.7% | 21.7% | 100% | 1.15 | 0.484 |

ML trên toàn bộ tập test (1119 cặp):

| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|---|
| LightGBM (ML, 12 features) | 1119 | 63.0% | 0.628 | 65.7% | 10.2% | - | 0.00 | 0.000 |

Lưu ý ML: dữ liệu chia theo CV nên gần như mọi JD của tập test đều có trong tập train, model ML có thể nhớ nhãn của JD (LLM thì không). Kết quả ML ở đây cao hơn lúc chạy thật với JD mới (đo trên JD chưa thấy: khoảng 51%, ml/TIEN_DO_ML.md). Độ trễ ML chỉ tính bước dự đoán, không tính bước trích xuất CV/JD bằng LLM và embedding.

## Ma trận nhầm lẫn

**LightGBM (ML, 12 features)** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 16 | 2 | 2 | 0 | 80% |
| Potential Fit | 5 | 10 | 5 | 0 | 50% |
| No Fit | 2 | 1 | 17 | 0 | 85% |

**groq-qwen3** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 0 | 7 | 13 | 0 | 0% |
| Potential Fit | 1 | 5 | 14 | 0 | 25% |
| No Fit | 0 | 3 | 17 | 0 | 85% |
