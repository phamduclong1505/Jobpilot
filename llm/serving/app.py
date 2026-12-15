"""Server model fine-tune JobPilot cho HF Space Gradio (free): API OpenAI-compatible tai /v1 + trang chat thu tai /.

Model GGUF tai tu HF Hub (GGUF_REPO, file *Q4_K_M.gguf). Chay tuan tu (1 request/lan, CPU 2 nhan).
"""
import os
import threading
import time
import uuid

import gradio as gr
import uvicorn
from fastapi import FastAPI
from llama_cpp import Llama

REPO = os.getenv("GGUF_REPO", "phamduclong/jobpilot-qwen2.5-1.5b-GGUF")
NAME = "jobpilot-ft"

llm = Llama.from_pretrained(REPO, filename="*Q4_K_M.gguf", n_ctx=8192, n_threads=2, verbose=False)
lock = threading.Lock()
api = FastAPI()


@api.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": NAME, "object": "model", "owned_by": "jobpilot"}]}


@api.post("/v1/chat/completions")
def chat(body: dict):
    with lock:
        out = llm.create_chat_completion(messages=body["messages"],
                                         temperature=float(body.get("temperature", 0.2)),
                                         max_tokens=body.get("max_tokens") or 1024)
    out.update(id=f"chatcmpl-{uuid.uuid4().hex[:12]}", model=NAME, created=int(time.time()))
    return out


def ui_chat(message, history):
    msgs = [*history, {"role": "user", "content": message}]
    return chat({"messages": msgs})["choices"][0]["message"]["content"]


app = gr.mount_gradio_app(api, gr.ChatInterface(ui_chat, type="messages", title="JobPilot FT"), path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
