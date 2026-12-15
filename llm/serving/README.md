---
title: JobPilot Model
sdk: gradio
sdk_version: 5.9.1
app_file: app.py
python_version: "3.10"
---

Model fine-tune JobPilot (Qwen2.5-1.5B-Instruct + LoRA) trên HF Space Gradio, hardware **ZeroGPU**.
API Gradio `/chat`: `(messages_json, temperature) -> text`. Backend gọi qua `gradio_client`:
đặt `FT_SPACE=<user>/<space>` và `HF_TOKEN` (để tính quota ZeroGPU theo tài khoản của bạn).

Upload: `hf upload <user>/<space> llm/serving . --repo-type space`

Chạy local thay Space (API OpenAI tại `FT_BASE_URL`, không đặt `FT_SPACE`): tải [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) rồi
`llama-server -hf phamduclong/jobpilot-qwen2.5-1.5b-GGUF:Q4_K_M --alias jobpilot-ft --port 8080`.
