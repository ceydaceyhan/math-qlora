"""4. hafta: unutma testi. İnce ayar genel yetenekleri bozdu mu?
Alan dışı 40 çoktan seçmeli soruyu temel modele ve ince ayarlı modele sorar.

  python src/eval_general.py --model qwen3:4b-instruct-2507-q4_K_M --name genel_temel
  python src/eval_general.py --model mathci --name genel_qlora
"""
import argparse
import re

import ollama

import common as c

SYSTEM = "Soruyu yanıtla. Yalnızca doğru şıkkın harfini yaz."

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
a = ap.parse_args()

rows = []
for q in c.read_jsonl(c.ROOT / "general" / "questions.jsonl"):
    text = q["question"] + "\n" + "\n".join(f"{l}) {ch}" for l, ch in zip("ABCD", q["choices"]))
    raw = ollama.chat(model=a.model, options={"temperature": 0, "seed": 0, "num_predict": 20},
                      messages=[{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": text}])["message"]["content"]
    m = re.search(r"\b([ABCD])\b", raw.upper())
    rows.append({"id": q["id"], "answer": q["answer"], "raw": raw, "ok": bool(m and m.group(1) == q["answer"])})

c.write_jsonl(c.OUT_DIR / f"{a.name}.jsonl", rows)
print(f"{a.name}: {sum(r['ok'] for r in rows)}/{len(rows)} doğru")
