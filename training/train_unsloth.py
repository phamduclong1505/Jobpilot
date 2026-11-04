"""Fine-tune QLoRA bang Unsloth - chay tren Kaggle Notebook (GPU T4, mien phi) hoac Colab.

Tren Kaggle:
  1. Bat GPU (Settings > Accelerator > GPU T4) va Internet.
  2. Upload data/train.jsonl len lam Kaggle Dataset (hoac len HF Hub).
  3. Cell 1:  !pip install -q unsloth
  4. Cell 2:  dan noi dung file nay, sua DATA_PATH / HF_REPO roi chay.
  5. Them HF_TOKEN vao Kaggle Secrets (Add-ons > Secrets) de push model.

Ket qua: adapter LoRA + file GGUF (q4_k_m) tren HF Hub, dung cho serving/.
"""
import os

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
DATA_PATH = "/kaggle/input/jobpilot-data/train.jsonl"
HF_REPO = "your-hf-username/jobpilot-qwen2.5-1.5b"  # TODO: doi thanh repo cua ban
MAX_LEN = 4096

model, tokenizer = FastLanguageModel.from_pretrained(
    BASE_MODEL, max_seq_length=MAX_LEN, load_in_4bit=True
)
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

ds = load_dataset("json", data_files=DATA_PATH, split="train")
ds = ds.map(
    lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
    remove_columns=ds.column_names,
)
split = ds.train_test_split(test_size=0.05, seed=42)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=split["train"],
    eval_dataset=split["test"],
    args=SFTConfig(
        dataset_text_field="text",
        max_seq_length=MAX_LEN,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        fp16=True,  # T4 khong ho tro bf16
        optim="adamw_8bit",
        seed=42,
        output_dir="outputs",
        report_to="none",  # doi thanh "wandb" neu muon log len W&B
    ),
)
# Chi tinh loss tren cau tra loi cua assistant (template ChatML cua Qwen)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
trainer.train()

token = os.environ.get("HF_TOKEN")
if token is None:
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass

model.push_to_hub(HF_REPO + "-lora", token=token)
tokenizer.push_to_hub(HF_REPO + "-lora", token=token)
model.push_to_hub_gguf(HF_REPO + "-GGUF", tokenizer, quantization_method="q4_k_m", token=token)
print("Pushed to", HF_REPO)
