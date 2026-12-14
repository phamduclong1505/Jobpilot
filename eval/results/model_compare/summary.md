Tập con của tập test chung (1119 mẫu, 97 CV; ml/HUONG_DAN.md): 60 mẫu (20 Good Fit, 20 Potential Fit, 20 No Fit).
Chấm trên 2 nhãn: Fit (Good Fit + Potential Fit) và No Fit; LLM trả 3 nhãn được gộp theo cùng cách. Balanced acc = trung bình recall 2 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~50%.

| Model | N | Balanced acc | Macro-F1 | Accuracy | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|
| _baseline: luôn đoán "Fit"_ | 60 | 50.0% | 0.400 | 66.7% | - | - | - |
| _baseline: đoán ngẫu nhiên_ | 60 | 46.2% | 0.442 | 45.0% | - | - | - |
| LightGBM (ML offline) | 60 | 51.2% | 0.491 | 50.0% | - | 0.00 | 0.000 |
| groq-qwen3 | 60 | 58.8% | 0.498 | 50.0% | 100% | 1.15 | 0.484 |

ML trên toàn bộ tập test (1119 cặp):

| Model | N | Balanced acc | Macro-F1 | Accuracy | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|
| LightGBM (ML offline) | 1119 | 65.4% | 0.653 | 65.3% | - | 0.00 | 0.000 |

Lưu ý ML: dữ liệu chia theo CV nên gần như mọi JD của tập test đều có trong tập train, model ML có thể nhớ nhãn của JD (LLM thì không), nên kết quả ML có thể cao hơn lúc chạy thật với JD mới. Độ trễ ML chỉ tính bước dự đoán, không tính bước tính embedding.

## Ma trận nhầm lẫn

**LightGBM (ML offline)** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|
| Fit | 19 | 21 | 0 | 48% |
| No Fit | 9 | 11 | 0 | 55% |

**groq-qwen3** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|
| Fit | 13 | 27 | 0 | 32% |
| No Fit | 3 | 17 | 0 | 85% |
