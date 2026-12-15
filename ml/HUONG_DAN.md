# ML: classifier Match

CV + JD → **Fit / No Fit** và điểm `100·P(Fit)`. Chạy offline (không LLM).

## Chạy
```
python ml/prepare_data.py      # làm sạch, bỏ trùng, chia theo CV → ml/data/{train,val,test}.jsonl
python ml/build_features.py    # 8 features → ml/data/features/
python ml/train.py             # grid search trên val, train lại trên train+val → backend/models/match/
python ml/train.py --test      # đo test, chỉ 1 lần khi đã chốt model
```
`train.py` cần scikit-learn (bị chặn trên máy dev Windows → chạy máy khác/Kaggle).

## Dữ liệu
- HF `cnamuangtoun/resume-job-description-fit`: 8000 cặp, chỉ 643 CV. Good + Potential Fit → **Fit**.
- Bỏ trùng/mâu thuẫn → 7987 cặp. Chia **theo CV** 70/15/15, seed 42: 5578 / 1290 / 1119 cặp.
- Chia theo CV vì chia ngẫu nhiên để cùng một CV nằm ở cả train và test: model học thuộc CV, điểm đo bị thổi phồng.

## Thư mục `ml/data/` (không vào git, sinh lại được bằng các lệnh trên)
| Đường dẫn | Nội dung | Tạo bởi |
|---|---|---|
| `train/val/test.jsonl` | cặp `{key, resume, jd, label}` đã làm sạch | `prepare_data.py` |
| `cache/emb_bge_small.npz` | cache embedding câu (xoá được, chạy lại chậm ~10 phút) | `build_features.py` |
| `features/{train,val,test}.csv` | 8 features mỗi cặp | `build_features.py` |
| `features/skill_vocab.json` | vocab skill từ CV tập train | `build_features.py` |
| `backend/models/match/rf.joblib`, `meta.json` (vào git) | model + tham số, kết quả đánh giá | `train.py` |

## Features ([match_features.py](../backend/app/match_features.py))
Embedding bge-small (cosine toàn văn, độ phủ câu), skill (cover, Jaccard), số năm kinh nghiệm và chênh lệch với JD, word overlap.
Không dùng feature chỉ phụ thuộc JD (model sẽ nhớ JD).

## Model
Random Forest của scikit-learn (`RandomForestClassifier`): 500 cây CART chia nút theo Gini, bootstrap, class balanced. Grid 36 bộ (`max_leaf_nodes`, `min_samples_leaf`, `max_features`) chọn theo balanced acc trên val, hoà thì lấy AUC cao hơn; sau đó train lại bộ đã chọn trên train+val.
`meta.json` ghi tham số theo tên của `RandomForestClassifier`.
Lưu `rf.joblib` + `meta.json`; đọc lại bằng `joblib.load(...)` (cần scikit-learn), `predict_proba(X)[:, 1]` = P(Fit).

## Kết quả
Backend ([match.py](../backend/app/match.py)) dùng `rf.joblib` (chưa có thì đọc `lgbm.txt` bản LightGBM ở trên) ra nhãn + điểm (100·P(Fit)), model fine-tune `jobpilot-ft` giải thích (không có phương án dự phòng).

**Val** (14/12/2026, nhãn Fit / No Fit, ngưỡng P(Fit) ≥ 0.5). Tham số chọn: 1024 lá, 2 mẫu/lá, colsample 0.6; model lưu là bản train lại trên train+val (6868 mẫu).

| Balanced acc | AUC | Recall Fit / No Fit |
|---|---|---|
| 66.7% | 0.716 | 64% / 70% |

Đoán bừa: 50%. Mọi bộ tham số tốt đều quanh 66–67% → giới hạn nằm ở features, không ở tham số.
Số trên đo bằng bản LightGBM (`boosting_type="rf"`); `train.py` đã chuyển sang `RandomForestClassifier` nhưng chưa train lại → cần chạy lại để cập nhật (kèm macro-F1, độ quan trọng feature).

**Test:** chưa đo. Chạy `python ml/train.py --test` 1 lần khi đã chốt model.

**Tiếp theo:** cải thiện features, rồi đo test.
