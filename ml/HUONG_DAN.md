# Classifier nhãn MATCH

Nhận một cặp CV–JD, trả về nhãn **Fit / No Fit** và xác suất P(Fit). Fit = Good Fit + Potential Fit của dataset.
Điểm match = `100·P(Fit)`. **Chạy offline hoàn toàn:** không gọi LLM, chỉ dùng embedding chạy local, regex và danh sách skill.

Tiến độ và kết quả: [TIEN_DO_ML.md](TIEN_DO_ML.md).

```
CV, JD ──► [embedding bge-small, regex số năm, danh sách skill] ──► 8 features ──► LightGBM ──► Fit / No Fit + P(Fit)
```

## Chạy

| Bước | Lệnh |
|---|---|
| 1. Dữ liệu | `python ml/prepare_data.py` |
| 2. Features | `python ml/build_features.py` |
| 3. Train | `pip install lightgbm scikit-learn pandas` rồi `python ml/train.py` |
| 4. Đo trên test (1 lần, khi đã chốt model) | `python ml/train.py --test` |

Mọi output nằm trong `ml/data/` (không vào git, sinh lại được).

## 1. Dữ liệu: `ml/prepare_data.py`

Dataset `cnamuangtoun/resume-job-description-fit` (Hugging Face): 8000 cặp, chỉ có **643 CV** và **351 JD** khác nhau,
nhãn khoảng 50% No Fit, 25% Potential Fit, 25% Good Fit. Classifier gộp Good Fit + Potential Fit thành **Fit**, nên hai lớp gần cân bằng.

- **Làm sạch** (`backend/app/text_clean.py`, dùng chung với backend): chuẩn hoá Unicode, đổi ký tự lạ,
  tách tiêu đề dính liền nội dung (`SkillsJava` → `Skills` xuống dòng `Java`), gộp khoảng trắng.
- **Bỏ trùng:** cặp trùng giữ một; cặp trùng mà mâu thuẫn nhãn thì bỏ hết. 8000 → 7987 cặp.
- **Chia theo CV** (không CV nào nằm ở hai tập), phân tầng theo nhãn đa số của CV, seed 42:

| Tập | Số CV | Số cặp | Dùng để |
|---|---|---|---|
| train | 449 | 5578 | Train |
| val | 97 | 1290 | Chọn tham số |
| test | 97 | 1119 | Đo **một lần** khi đã chốt model |

- Output: `ml/data/{train,val,test}.jsonl`, mỗi dòng `{key, resume, jd, label}`.
  `key` = 16 ký tự đầu của sha1(CV gốc + `\x00` + JD gốc).
- `llm/prepare_data.py` chia CV giống hệt (seed 42, 70/15/15). Nếu một bên đổi cách chia thì không dùng test của bên này cho model bên kia.

## 2. Features: `ml/build_features.py`

Logic: `pair_features` trong `backend/app/match_features.py` (dùng chung với backend, để lúc train và lúc chạy thật tính giống nhau).
Embedding: `BAAI/bge-small-en-v1.5` chạy bằng onnxruntime trên CPU, cache ở `ml/data/cache/emb_bge_small.npz`.

| # | Feature | Cách tính |
|---|---|---|
| 1 | `emb_cos_full` | cosine giữa embedding trung bình các câu CV và các câu JD |
| 2 | `sent_cover_mean` | trung bình, trên từng câu JD, cosine lớn nhất với một câu CV |
| 3 | `sent_cover_frac` | tỉ lệ câu JD có câu CV khớp (cosine ≥ 0.75) |
| 4 | `skill_cover` | tỉ lệ skill của JD có trong CV |
| 5 | `skill_jaccard` | Jaccard giữa skill của CV và JD |
| 6 | `cv_years` | số năm kinh nghiệm của CV: cộng các khoảng ngày tháng (regex), cắt 0..40 |
| 7 | `years_gap` | cv_years − số năm JD yêu cầu ("N+ years ... experience"), cắt [−10, 10] (0 nếu JD không yêu cầu) |
| 8 | `word_overlap` | tỉ lệ từ (khác nhau) của JD có trong CV |

Skill dò trên văn bản bằng danh sách 937 cụm gom từ mục Skills của CV tập train (`skill_vocab.json`).
Không dùng features chỉ phụ thuộc vào JD (vd độ dài JD): chúng giúp model nhớ từng JD thay vì đo độ khớp.

Output: `ml/data/features/{train,val,test}.csv` (key, label, 8 features) và `skill_vocab.json`.

## 3. Model: `ml/train.py`

- LightGBM nhị phân (`LGBMClassifier`, kiểu scikit-learn), `class_weight="balanced"`. Dự đoán Fit khi P(Fit) ≥ 0.5.
- Thử các bộ tham số trong `PARAM_GRID` (`num_leaves`, `learning_rate`, `min_child_samples`, `colsample_bytree`),
  mỗi bộ dùng early stopping trên val; chọn bộ có balanced accuracy cao nhất trên val.
- Output trong `ml/data/model/`:
  - `lgbm.txt`: model, đọc lại bằng `lgb.Booster(model_file=...)`, không cần scikit-learn; `predict` trả về P(Fit).
  - `meta.json`: thứ tự features, nhãn, tham số, số cây, kết quả, skill vocab (backend cần để dò skill).

## 4. Đánh giá

Chỉ số: balanced accuracy (đoán bừa ~50%), macro-F1, AUC, recall từng nhãn.

- Chỉnh tham số trên val; test chỉ đo một lần khi đã chốt model.
- Mỗi tập chỉ có 97 CV nên kết quả dao động nhiều: chênh dưới 2–3 điểm phần trăm coi như không khác nhau.
- Dữ liệu chia theo CV nên gần như mọi JD của val và test đều có trong train. Vì vậy không dùng features chỉ phụ thuộc vào JD.
