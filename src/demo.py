"""Canlı demo: aynı problemi temel modele ve ince ayarlı modele sırayla çözdürür.

  python src/demo.py omr-01733            # test kümesinden bir problem (kimliğiyle)
  python src/demo.py "What is 17 * 23?"   # kendi yazdığın bir problem
  python src/demo.py omr-03077 --only mathci

Ayarlar ölçümlerle aynı. Aynı sistem istemi, temperature 0, seed 0, 900 belirteç. Yanıt üretilirken
ekrana akar. Sonunda belirteç sayısı, süre, bütçeye takılıp takılmadığı ve problem test kümesindense
doğru olup olmadığı yazılır.
"""
import argparse
import sys
import time

import ollama

import common as c
import scoring

BASE = "qwen3:4b-instruct-2507-q4_K_M"
TUNED = "mathci"

ap = argparse.ArgumentParser()
ap.add_argument("problem", help="test kümesinden bir kimlik (omr-01733 gibi) ya da problemin kendisi")
ap.add_argument("--only", choices=[BASE, TUNED, "base", "mathci"], help="yalnızca bir model")
ap.add_argument("--max-tokens", type=int, default=900)
a = ap.parse_args()

gold = None
problem = a.problem
if a.problem.startswith("omr-"):
    found = [q for q in c.read_jsonl(c.DATA_DIR / "questions_test.jsonl") if q["id"] == a.problem]
    if not found:
        sys.exit(f"{a.problem} test kümesinde yok.")
    problem, gold = found[0]["problem"], found[0]["answer"]

models = [BASE, TUNED]
if a.only:
    models = [BASE] if a.only in (BASE, "base") else [TUNED]

print("\nPROBLEM\n" + problem + ("\n(doğru yanıt " + gold + ")" if gold else "") + "\n")
for model in models:
    print("=" * 70)
    print(f"{'Temel model' if model == BASE else 'İnce ayarlı model'} ({model})")
    print("=" * 70)
    t0, raw, last = time.time(), [], {}
    stream = ollama.chat(model=model, stream=True,
                         messages=[{"role": "system", "content": c.SYSTEM},
                                   {"role": "user", "content": c.user_prompt(problem)}],
                         options={"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": a.max_tokens})
    try:
        for chunk in stream:
            piece = chunk["message"]["content"]
            raw.append(piece)
            print(piece, end="", flush=True)
            last = chunk
    except ollama.ResponseError as e:
        print(f"\n[Ollama üretimi durdurdu: {e}]")
    secs = time.time() - t0
    cut = last.get("done_reason") == "length"
    print("\n" + "-" * 70)
    line = f"{last.get('eval_count', 0)} belirteç, {secs:.0f} sn"
    if cut:
        line += f", {a.max_tokens} belirteçlik bütçeye takıldı"
    if gold is not None:
        row = scoring.grade({"raw": "".join(raw), "gold": gold})
        line += f", yanıt {row['pred']!r}, " + ("DOĞRU" if row["ok"] else "YANLIŞ")
    print(line + "\n")
