# Tiến độ LLM (12/12/2026)

| Bước | Trạng thái |
|---|---|
| 1. Dữ liệu | ⏳ train 476/1200, val/test 0/150. Còn ~850 lần gọi teacher. Đang hết quota Gemini + Groq |
| 2. Fine-tune | ⏸ script sẵn, chưa chạy |
| 3. Eval | ⏸ chưa có script |
| 4. Deploy GGUF | ⏸ |

Ghi chú: cache teacher không lưu tên model (không biết mẫu nào do Gemini/Groq viết) — nên thêm. Muốn nhanh: `--n-train 600`.
