"""Fine-tune QLoRA bang Unsloth - chay tren Kaggle Notebook (GPU T4, mien phi) hoac Colab.

Tren Kaggle:
  1. Bat GPU (Settings > Accelerator > GPU T4) va Internet.
  2. Tao llm/data/train.jsonl + val.jsonl bang llm/prepare_data.py --teacher ... (LLM chi GIAI THICH
     nhan, xem EXPLAIN_SYSTEM), upload CA HAI file chung 1 Kaggle Dataset (hoac len HF Hub).
     val.jsonl dung de theo doi overfit (eval_loss); khong co thi tu tach 5% tu train.
     KHONG upload test.jsonl: chi dung de cham sau cung.
  3. Cell 1:  !pip install -q unsloth
  4. Cell 2:  dan noi dung file nay, sua DATA_PATH / HF_REPO roi chay.
  5. Them HF_TOKEN vao Kaggle Secrets (Add-ons > Secrets) de push model.

Ket qua: adapter LoRA + file GGUF (q4_k_m) tren HF Hub, dung cho llm/serving/.
"""
import math
import os

# Kaggle chi con "GPU T4 x2"; Unsloth khong ho tro multi-GPU -> chi dung GPU 0.
# Phai dat TRUOC khi import torch/unsloth.
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
DATA_PATH = "/kaggle/input/jobpilot-data/train.jsonl"
HF_REPO = "phamduclong/jobpilot-qwen2.5-1.5b"  # TODO: doi thanh repo cua ban
MAX_LEN = 4096

if not os.path.exists(DATA_PATH):  # tu tim train.jsonl trong cac dataset da add
    import glob

    found = glob.glob("/kaggle/input/**/train.jsonl", recursive=True) + glob.glob(
        "/content/**/train.jsonl", recursive=True
    )
    if not found:
        raise FileNotFoundError("Khong thay train.jsonl - da Add Input dataset vao notebook chua?")
    DATA_PATH = found[0]
VAL_PATH = os.path.join(os.path.dirname(DATA_PATH), "val.jsonl")
print("DATA_PATH =", DATA_PATH, "| VAL_PATH =", VAL_PATH if os.path.exists(VAL_PATH) else "(khong co, tach 5% tu train)")


def get_secret(name):
    """Doc tu bien moi truong, neu khong co thi doc tu Kaggle Secrets."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        return None


# Monitoring: co WANDB_API_KEY -> log len W&B (xem tren web), khong co -> TensorBoard
# (trong notebook: %load_ext tensorboard  roi  %tensorboard --logdir outputs/runs)
if get_secret("WANDB_API_KEY"):
    os.environ["WANDB_API_KEY"] = get_secret("WANDB_API_KEY")
    os.environ.setdefault("WANDB_PROJECT", "jobpilot-finetune")
    REPORT_TO = "wandb"
else:
    REPORT_TO = "tensorboard"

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

def to_text(path):
    d = load_dataset("json", data_files=path, split="train")
    return d.map(lambda ex: {"text": tokenizer.apply_chat_template(ex["messages"], tokenize=False)},
                 remove_columns=d.column_names)


if os.path.exists(VAL_PATH):  # val tach theo CV (llm/prepare_data.py): khong CV nao trung voi train
    split = {"train": to_text(DATA_PATH), "test": to_text(VAL_PATH)}
else:
    split = to_text(DATA_PATH).train_test_split(test_size=0.05, seed=42)
print(f"train {len(split['train'])} mau, val {len(split['test'])} mau")

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,  # TRL moi: 'tokenizer' doi ten thanh 'processing_class'
    train_dataset=split["train"],
    eval_dataset=split["test"],
    args=SFTConfig(
        dataset_text_field="text",
        max_length=MAX_LEN,  # TRL moi: 'max_seq_length' doi ten thanh 'max_length'
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=2e-4,
        warmup_steps=3,  # ~3% cua ~104 step (828 mau / batch 16 x 2 epoch); transformers moi bo warmup_ratio
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="no",
        fp16=True,  # T4 khong ho tro bf16
        optim="adamw_8bit",
        seed=42,
        output_dir="outputs",
        report_to=REPORT_TO,
        run_name="qwen2.5-1.5b-qlora",
    ),
)
# Chi tinh loss tren cau tra loi cua assistant (template ChatML cua Qwen)
trainer = train_on_responses_only(
    trainer,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
# Baseline: perplexity cua model goc (LoRA moi khoi tao, B=0 nen output = model goc) tren cung tap val
base_metrics = trainer.evaluate()
base_ppl = math.exp(base_metrics["eval_loss"])
print(f"Baseline: eval_loss={base_metrics['eval_loss']:.4f} | perplexity={base_ppl:.2f}")
trainer.log({"baseline/eval_loss": base_metrics["eval_loss"], "baseline/eval_perplexity": base_ppl})

trainer.train()

# Validation cuoi cung: eval_loss + perplexity, so voi baseline
metrics = trainer.evaluate()
metrics["eval_perplexity"] = math.exp(metrics["eval_loss"])
metrics["baseline_perplexity"] = base_ppl
trainer.log_metrics("eval", metrics)
trainer.log({"final/eval_perplexity": metrics["eval_perplexity"]})
print(f"Perplexity: {base_ppl:.2f} -> {metrics['eval_perplexity']:.2f} "
      f"({(1 - metrics['eval_perplexity'] / base_ppl) * 100:.1f}% giam)")

# Ghi ket qua ra file de tai ve du an (Kaggle: tab Output, hoac
#   kaggle kernels output <user>/<notebook> -p llm/results)
import json

OUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
with open(os.path.join(OUT_DIR, "metrics.json"), "w", encoding="utf-8") as f:
    json.dump(
        {
            "base_model": BASE_MODEL,
            "hf_repo": HF_REPO,
            "train_samples": len(split["train"]),
            "val_samples": len(split["test"]),
            "baseline_eval_loss": base_metrics["eval_loss"],
            "baseline_perplexity": base_ppl,
            **metrics,
        },
        f,
        indent=2,
    )
print("Saved", os.path.join(OUT_DIR, "metrics.json"))

token = get_secret("HF_TOKEN")

model.push_to_hub(HF_REPO + "-lora", token=token)
tokenizer.push_to_hub(HF_REPO + "-lora", token=token)
model.push_to_hub_gguf(HF_REPO + "-GGUF", tokenizer, quantization_method="q4_k_m", token=token)
print("Pushed to", HF_REPO)
