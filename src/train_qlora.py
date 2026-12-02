"""3. hafta: QLoRA eğitimi. Google Colab'deki T4 kartında çalışır, Mac'te çalışmaz.

  python src/train_qlora.py --rank 16 --epochs 2 --seed 42

Hocanın örnek projesindeki train.py ile aynı yapı: 4 bitlik NF4 temel model, bütün doğrusal
katmanlara LoRA, kayıp yalnızca yanıt (çözüm) üzerinde hesaplanır.
"""
import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN = 1024

ap = argparse.ArgumentParser()
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--lr", type=float, default=2e-4)
a = ap.parse_args()

run = Path(f"runs/r{a.rank}_e{a.epochs:g}_s{a.seed}")
run.mkdir(parents=True, exist_ok=True)

# bf16, Ampere (RTX 30xx) ve sonrası kartlarda var. Colab'deki T4 daha eski, orada fp16 kullanılır.
bf16 = torch.cuda.get_device_capability()[0] >= 8
dtype = torch.bfloat16 if bf16 else torch.float16
print("Kart:", torch.cuda.get_device_name(0), "| hassasiyet:", "bf16" if bf16 else "fp16")

tok = AutoTokenizer.from_pretrained(MODEL_ID)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, device_map="auto")

files = {"train": "data/train.jsonl"}
if Path("data/val.jsonl").exists() and Path("data/val.jsonl").stat().st_size > 0:
    files["validation"] = "data/val.jsonl"
data = load_dataset("json", data_files=files)


def n_tokens(ex):
    # Sohbet şablonu elle yazılmaz, modelin kendi şablonu uygulanır.
    text = tok.apply_chat_template(ex["prompt"] + ex["completion"], tokenize=False)
    return {"n_tokens": len(tok(text)["input_ids"])}


data = data.map(n_tokens)
for split in data:
    lens = data[split]["n_tokens"]
    too_long = sum(n > MAX_LEN for n in lens)
    print(f"{split}: {len(lens)} örnek, ortalama {sum(lens) / len(lens):.0f} belirteç, "
          f"en uzun {max(lens)}, {MAX_LEN} üstü {too_long} (atılıyor)")
# Uzun örnekler sessizce kesilmesin diye eğitimden önce atılır.
data = data.filter(lambda ex: ex["n_tokens"] <= MAX_LEN)
data = data.remove_columns([col for col in data["train"].column_names if col not in ("prompt", "completion")])

lora = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                  target_modules="all-linear", task_type="CAUSAL_LM")

has_val = "validation" in data
args = SFTConfig(
    output_dir=str(run), seed=a.seed,
    num_train_epochs=a.epochs, learning_rate=a.lr,
    lr_scheduler_type="cosine", warmup_ratio=0.03,
    per_device_train_batch_size=2, gradient_accumulation_steps=8,  # etkin yığın 16
    max_length=MAX_LEN,  # eski TRL sürümlerinde adı max_seq_length
    gradient_checkpointing=True, optim="paged_adamw_8bit",
    bf16=bf16, fp16=not bf16,
    eval_strategy="steps" if has_val else "no", eval_steps=20,
    save_strategy="no", logging_steps=5, report_to="none",
)

trainer = SFTTrainer(model=model, args=args, peft_config=lora, processing_class=tok,
                     train_dataset=data["train"],
                     eval_dataset=data["validation"] if has_val else None)
# fp16 ile eğitimde (T4) eğitilen LoRA ağırlıkları float32 olmalı, yoksa
# "Attempting to unscale FP16 gradients" hatası çıkar.
for p_ in trainer.model.parameters():
    if p_.requires_grad:
        p_.data = p_.data.float()
torch.cuda.reset_peak_memory_stats()
result = trainer.train()
trainer.save_model(str(run / "adapter"))

peak = torch.cuda.max_memory_allocated() / 1e9
log = trainer.state.log_history
info = {"model": MODEL_ID, "rank": a.rank, "alpha": 2 * a.rank, "epochs": a.epochs, "seed": a.seed,
        "lr": a.lr, "max_len": MAX_LEN, "gpu": torch.cuda.get_device_name(0),
        "precision": "bf16" if bf16 else "fp16", "peak_vram_gb": round(peak, 2),
        "train_seconds": round(result.metrics["train_runtime"]),
        "final_eval_loss": next((x["eval_loss"] for x in reversed(log) if "eval_loss" in x), None)}
(run / "run_info.json").write_text(json.dumps(info, indent=2))
(run / "log_history.json").write_text(json.dumps(log, indent=2))
print(json.dumps(info, indent=2))

# Rapor için kayıp eğrisi: eğitim ve doğrulama aynı grafikte.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

tr = [(x["step"], x["loss"]) for x in log if "loss" in x]
ev = [(x["step"], x["eval_loss"]) for x in log if "eval_loss" in x]
plt.figure(figsize=(6, 4))
plt.plot(*zip(*tr), label="eğitim kaybı")
if ev:
    plt.plot(*zip(*ev), marker="o", label="doğrulama kaybı")
plt.xlabel("adım"); plt.ylabel("kayıp"); plt.legend(); plt.title(run.name); plt.tight_layout()
plt.savefig(run / "loss.png", dpi=150)
