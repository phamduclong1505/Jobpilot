---
title: JobPilot Model
sdk: docker
app_port: 7860
---

Server llama.cpp chạy model fine-tune JobPilot. API tương thích OpenAI tại `/v1/chat/completions`.

Chạy local (không cần Docker): tải [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) rồi
`llama-server -hf <user>/jobpilot-qwen2.5-1.5b-GGUF:Q4_K_M --alias jobpilot-ft --port 8080`.
