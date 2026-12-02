"""3. hafta: adaptörü tam hassasiyetli temel modele katar. Mac'te, işlemci üzerinde çalışır.

  python src/merge.py runs/r16_e2_s42/adapter

4 bitlik ağırlıklara değil bf16 temel modele katılır, niceleme ondan sonra yapılır.
4 milyar parametreli model için 8-10 GB bellek ister, başka uygulamaları kapat.
"""
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
adapter = sys.argv[1]

base = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16, device_map="cpu")
merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
merged.save_pretrained("merged")
AutoTokenizer.from_pretrained(MODEL_ID).save_pretrained("merged")
print("merged/ klasörüne yazıldı")
