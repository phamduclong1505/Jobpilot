Tập test: data/test.jsonl (300 mẫu, chia theo CV). Classifier train lại trong script trên data/ml/ trừ mọi cặp có CV nằm trong test (không CV nào trùng giữa train và test, giống điều kiện của LLM).
Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%. Lỗi nặng = nhầm giữa Good Fit và No Fit.

## Cùng tập con LLM (60 mẫu: 20 Good Fit, 20 Potential Fit, 20 No Fit)

| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|---|
| _baseline: luôn đoán "Potential Fit"_ | 60 | 33.3% | 0.167 | 33.3% | 0.0% | - | - | - |
| _baseline: đoán ngẫu nhiên_ | 60 | 23.3% | 0.233 | 23.3% | 25.0% | - | - | - |
| **ml-classifier** | 60 | 65.0% | 0.647 | 65.0% | 10.0% | 100% | 0.00 | 0.000 |
| groq-gpt-oss | 0/60 (chưa xong) | - | - | - | - | - | - | - |

## Classifier trên toàn bộ test (300 mẫu: 60 Good Fit, 69 Potential Fit, 171 No Fit)

| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|---|
| _baseline: luôn đoán "No Fit"_ | 300 | 33.3% | 0.242 | 57.0% | 20.0% | - | - | - |
| _baseline: đoán ngẫu nhiên_ | 300 | 33.9% | 0.320 | 34.0% | 27.0% | - | - | - |
| **ml-classifier** | 300 | 54.5% | 0.504 | 50.0% | 13.7% | 100% | 0.00 | 0.000 |

## Ma trận nhầm lẫn

**ml-classifier (60 mẫu)** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 15 | 2 | 3 | 0 | 75% |
| Potential Fit | 2 | 14 | 4 | 0 | 70% |
| No Fit | 3 | 7 | 10 | 0 | 50% |

**ml-classifier (300 mẫu)** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 39 | 5 | 16 | 0 | 65% |
| Potential Fit | 11 | 39 | 19 | 0 | 57% |
| No Fit | 25 | 74 | 72 | 0 | 42% |
