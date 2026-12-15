---
title: JobPilot Model
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
python_version: "3.10"
---

Server chạy model fine-tune JobPilot (GGUF q4_k_m, llama-cpp-python) trên HF Space Gradio (CPU free).
API tương thích OpenAI: `GET /v1/models`, `POST /v1/chat/completions` (model `jobpilot-ft`).
Backend: `FT_BASE_URL=https://<user>-<space>.hf.space/v1`. Trang `/` là giao diện chat thử.

Upload lên Space: `hf upload <user>/<space> llm/serving . --repo-type space`

Chạy local không cần Space: tải [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) rồi
`llama-server -hf phamduclong/jobpilot-qwen2.5-1.5b-GGUF:Q4_K_M --alias jobpilot-ft --port 8080`.
