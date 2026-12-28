"""Hugging Face modelini test kümesinde ölçer, Ollama'daki niceliklenmiş modelle karşılaştırmak için.

Colab'de T4 ile çalışır. Model üretimi burada yapılır, puanlama Mac'te rescore.py ile aynı
denetleyiciyle yapılır. Böylece Ollama ölçümleriyle birebir aynı kurallar kullanılır.

  python eval_hf.py                 # adaptör fp16 temel modele katılır (birleştirilmiş HF modeli)
  python eval_hf.py --mode nf4      # 4 bitlik temel model + ayrı adaptör (eğitimdeki koşul)

Ayarlar Ollama ölçümleriyle aynı. Aynı sistem istemi, açgözlü çözümleme (temperature 0),
900 belirteçlik bütçe. Üretim 16'lık yığınlarla yapılır. Yarıda kalırsa aynı komutla devam eder.
Çıktı: <ad>.jsonl ve <ad>.meta.json. Bu iki dosya Mac'te outputs/ klasörüne konur ve
python src/rescore.py <ad> çalıştırılır.
"""
import argparse
import datetime
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen3-4B-Instruct-2507"
SYSTEM = "Solve the problem in short steps. End with one line: 'Answer: <result>'."
RUNS = "/content/drive/MyDrive/math-qlora-runs"

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["merged", "nf4"], default="merged")
ap.add_argument("--adapter", default=f"{RUNS}/r16_e2_s42/adapter")
ap.add_argument("--test", default=f"{RUNS}/questions_test.jsonl")
ap.add_argument("--outdir", default=RUNS)
ap.add_argument("--max-tokens", type=int, default=900)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

name = "test_hf" if a.mode == "merged" else "test_hf_nf4"
final = os.path.join(a.outdir, f"{name}.jsonl")
partial = os.path.join(a.outdir, f"{name}.partial.jsonl")
if os.path.exists(final):
    raise SystemExit(f"{final} zaten var. Yeniden ölçmek için önce onu sil.")

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "left"
if a.mode == "merged":
    from peft import PeftModel
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, a.adapter).merge_and_unload()
else:
    from peft import PeftModel
    from transformers import BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.float16)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, a.adapter)
model.eval()

eos = model.generation_config.eos_token_id
eos = set(eos if isinstance(eos, list) else [eos]) | {tok.convert_tokens_to_ids("<|im_end|>")}
questions = [json.loads(l) for l in open(a.test, encoding="utf-8")]
done = {}
if os.path.exists(partial):
    done = {r["id"]: r for r in map(json.loads, open(partial, encoding="utf-8"))}
    print(f"Yarım kalan ölçüm bulundu, {len(done)} problem hazır.")
todo = [q for q in questions if q["id"] not in done]
# Benzer uzunluktaki istemler aynı yığına girsin, dolgu az olsun.
todo.sort(key=lambda q: len(q["problem"]))

with open(partial, "a", encoding="utf-8") as out:
    for i in range(0, len(todo), a.batch):
        batch = todo[i:i + a.batch]
        texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                          {"role": "user", "content": q["problem"]}],
                                         tokenize=False, add_generation_prompt=True) for q in batch]
        enc = tok(texts, return_tensors="pt", padding=True).to("cuda")
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=a.max_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.pad_token_id)
        secs = time.time() - t0
        for q, ids in zip(batch, gen[:, enc["input_ids"].shape[1]:].tolist()):
            stop = next((k for k, t in enumerate(ids) if t in eos), None)
            n = stop if stop is not None else len(ids)
            row = {"id": q["id"], "source": q["source"], "problem": q["problem"], "gold": q["answer"],
                   "raw": tok.decode(ids[:n], skip_special_tokens=True).strip(), "tokens": n,
                   "done_reason": "stop" if stop is not None else "length", "truncated": stop is None,
                   "eval_ms": 0, "prompt_ms": 0, "seconds": round(secs / len(batch), 2), "retrieved": []}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()
            done[q["id"]] = row
        print(f"{len(done)}/{len(questions)}  son yığın {secs:.0f} sn", flush=True)

rows = [done[q["id"]] for q in questions]
with open(final, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
meta = {"model": f"hf-{a.mode}-fp16" if a.mode == "merged" else "hf-nf4-adapter", "cond": "zero", "split": "test",
        "max_tokens": a.max_tokens, "limit": None, "k": None, "retrieval": None, "emb": None, "digest": None,
        "name": name, "n": len(rows), "temperature": 0, "seed": 0, "batch": a.batch,
        "transformers": __import__("transformers").__version__, "gpu": torch.cuda.get_device_name(0),
        "finished": datetime.datetime.now().isoformat(timespec="minutes"),
        "minutes": round(sum(r["seconds"] for r in rows) / 60, 1)}
with open(os.path.join(a.outdir, f"{name}.meta.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, ensure_ascii=False, indent=1)
os.remove(partial)
cut = sum(r["truncated"] for r in rows)
print(f"{name} bitti. {len(rows)} problem, {cut} yanıt bütçeye takıldı. Dosyalar {a.outdir} klasöründe.")
