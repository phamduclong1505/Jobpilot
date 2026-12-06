| Model | N | JSON hợp lệ | Accuracy label | Độ trễ TB (s) |
|---|---|---|---|---|
| _baseline: luôn đoán "No Fit"_ | 50 | - | 66.0% | - |
| jobpilot-ft | 50 | 100.0% | 56.0% | 14.18 |
| groq-gpt-oss | 50 | 100.0% | 40.0% | 10.74 |

## Ma trận nhầm lẫn

**jobpilot-ft** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 5 | 3 | 4 | 0 | 42% |
| Potential Fit | 2 | 1 | 2 | 0 | 20% |
| No Fit | 7 | 4 | 22 | 0 | 67% |

**groq-gpt-oss** (hàng = nhãn đúng, cột = model đoán)

| Đúng \ Đoán | Good Fit | Potential Fit | No Fit | (khac/loi) | Recall |
|---|---|---|---|---|---|
| Good Fit | 1 | 7 | 4 | 0 | 8% |
| Potential Fit | 0 | 3 | 2 | 0 | 60% |
| No Fit | 0 | 17 | 16 | 0 | 48% |
