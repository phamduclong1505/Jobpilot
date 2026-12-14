# ML: classifier Match

CV + JD → **Fit / No Fit** và điểm `100·P(Fit)`. Chạy offline (không LLM). Tiến độ: [TIEN_DO_ML.md](TIEN_DO_ML.md).

## Chạy
```
python ml/prepare_data.py      # làm sạch, bỏ trùng, chia theo CV → ml/data/{train,val,test}.jsonl
python ml/build_features.py    # 8 features → ml/data/features/
python ml/train.py             # grid search trên val → ml/data/model/
python ml/train.py --test      # đo test, chỉ 1 lần khi đã chốt model
```
`train.py` cần scikit-learn (bị chặn trên máy dev Windows → chạy máy khác/Kaggle).

## Dữ liệu
- HF `cnamuangtoun/resume-job-description-fit`: 8000 cặp, chỉ 643 CV. Good + Potential Fit → **Fit**.
- Bỏ trùng/mâu thuẫn → 7987 cặp. Chia **theo CV** 70/15/15, seed 42: 5578 / 1290 / 1119 cặp.
- Chia theo CV vì chia ngẫu nhiên làm model học thuộc CV (69.7% ảo → 54.5% thật).

## Features ([match_features.py](../backend/app/match_features.py))
Embedding bge-small (cosine toàn văn, độ phủ câu), skill (cover, Jaccard), số năm kinh nghiệm và chênh lệch với JD, word overlap.
Không dùng feature chỉ phụ thuộc JD (model sẽ nhớ JD).

## Model
Random Forest qua LightGBM (`boosting_type="rf"`), 500 cây, class balanced. Grid 27 bộ (`num_leaves`, `min_child_samples`, `colsample_bytree`) chọn theo balanced acc trên val.
Lưu `lgbm.txt` + `meta.json`; backend đọc bằng `lgb.Booster`, không cần scikit-learn.
