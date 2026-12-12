Tập con của tập test chung (1119 mẫu, 97 CV; training/HUONG_DAN_CHIA_DATA.md): 60 mẫu (20 Good Fit, 20 Potential Fit, 20 No Fit).
Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%. Lỗi nặng = nhầm giữa Good Fit và No Fit.

| Model | N | Balanced acc | Macro-F1 | Accuracy | Lỗi nặng (Good↔No) | JSON hợp lệ | Độ trễ TB (s) | Chi phí / 1000 mẫu ($) |
|---|---|---|---|---|---|---|---|---|
| _baseline: luôn đoán "Potential Fit"_ | 60 | 33.3% | 0.167 | 33.3% | 0.0% | - | - | - |
| _baseline: đoán ngẫu nhiên_ | 60 | 35.0% | 0.346 | 35.0% | 23.3% | - | - | - |
