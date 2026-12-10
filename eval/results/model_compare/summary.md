| Model | N | JSON hợp lệ | Accuracy label | Độ trễ TB (s) |
|---|---|---|---|---|
| _baseline: luôn đoán "Potential Fit"_ | 60 | - | 33.3% | - |
| jobpilot-ft | 60 | 100.0% | 33.3% | 13.32 |
| groq-gpt-oss | 60 | 100.0% | 30.0% | 10.41 |

## Ma trận nhầm lẫn

**jobpilot-ft** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 6 | 3 | 11 | 0 | 30% |
| Potential Fit | 4 | 2 | 14 | 0 | 10% |
| No Fit | 4 | 4 | 12 | 0 | 60% |

**groq-gpt-oss** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 1 | 9 | 10 | 0 | 5% |
| Potential Fit | 0 | 9 | 11 | 0 | 45% |
| No Fit | 0 | 12 | 8 | 0 | 40% |
