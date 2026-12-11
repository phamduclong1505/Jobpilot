Train 6400 mẫu, test 1600 mẫu (chia ngẫu nhiên, CV/JD có thể trùng với train).
Balanced acc = trung bình recall 3 nhãn: đoán bừa hay luôn đoán 1 nhãn đều ~33%.

| Model | Accuracy | Balanced acc | Macro-F1 | Recall Good / Potential / No |
|---|---|---|---|---|
| **TF-IDF + logistic regression** | 69.4% | 69.7% | 0.684 | 74% / 66% / 69% |
| Đoán ngẫu nhiên | 32.2% | 31.8% | 0.311 | 30% / 32% / 34% |
