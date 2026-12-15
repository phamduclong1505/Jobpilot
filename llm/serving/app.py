"""Server model fine-tune JobPilot cho HF Space Gradio + ZeroGPU.

Qwen2.5-1.5B-Instruct (bf16) + LoRA da fine-tune (llm/train_unsloth.py), merge 1 lan luc khoi dong.
GPU chi cap trong ham @spaces.GPU. API Gradio "/chat": (messages_json, temperature) -> text tra loi.
Backend goi bang gradio_client (app/llm.py, bien FT_SPACE).
"""
import json
import os

import gradio as gr
import spaces
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = os.getenv("BASE_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
LORA = os.getenv("LORA_REPO", "phamduclong/jobpilot-qwen2.5-1.5b-lora")

tok = AutoTokenizer.from_pretrained(LORA)  # chat template giong luc train
model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16)
# ZeroGPU: luc khoi dong chua co GPU that -> nap + merge LoRA tren CPU, .to("cuda") do spaces xu ly
model = PeftModel.from_pretrained(model, LORA, torch_device="cpu").merge_and_unload().to("cuda").eval()


@spaces.GPU(duration=60)
def chat(messages_json: str, temperature: float = 0.2) -> str:
    messages = json.loads(messages_json)
    enc = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                  return_dict=True).to("cuda")
    ids = enc["input_ids"]
    sample = temperature > 0
    out = model.generate(**enc, max_new_tokens=768, do_sample=sample, temperature=temperature if sample else None,
                         top_p=0.9 if sample else None, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


demo = gr.Interface(
    chat,
    [gr.Textbox(label="messages (JSON list OpenAI)", lines=8,
                value='[{"role": "user", "content": "hi"}]'),
     gr.Slider(0, 1, value=0.2, label="temperature")],
    gr.Textbox(label="output"),
    title="JobPilot FT", api_name="chat",
)

if __name__ == "__main__":
    demo.launch()
