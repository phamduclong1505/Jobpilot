# Chay model fine-tune (GGUF) bang llama.cpp server tren Hugging Face Space (CPU free).
# Server nay co API tuong thich OpenAI tai /v1, nen backend chi can dat:
#   FT_BASE_URL=https://<user>-<space>.hf.space/v1
FROM ghcr.io/ggml-org/llama.cpp:server

# TODO: doi thanh repo GGUF cua ban (output cua training/train_unsloth.py)
ENV HF_REPO=your-hf-username/jobpilot-qwen2.5-1.5b-GGUF:Q4_K_M

EXPOSE 7860
ENTRYPOINT []
CMD ["sh", "-c", "/app/llama-server -hf $HF_REPO --alias jobpilot-ft --host 0.0.0.0 --port 7860 -c 8192 -t 2"]
