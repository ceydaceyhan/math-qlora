"""Bir modeli bir koşulda ölçer. Tek betik bütün koşullara hizmet eder.

Örnekler
  python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond zero --split val --name val_zero
  python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond few  --split val --name val_few
  python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond rag  --split val --name val_rag
  python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond zero --split val --limit 50 --max-tokens 2048 --name val_zero_2048
  python src/eval.py --model mathci --cond zero --split test --name test_qlora
  python src/eval.py --model gold --cond zero --split fresh --name deneme     (Ollama gerekmez)

Ölçüt son yanıt doğruluğudur. Model yanıtı SymPy ile doğru yanıtla karşılaştırılır.
Her yanıt geldikçe logs/eval/<ad>.partial.jsonl dosyasına yazılır. Ölçüm yarıda kesilirse
(Ctrl+C, bilgisayar uyudu, Ollama kapandı) aynı komutu tekrar çalıştır, kaldığı yerden devam eder.
Bitince logs/eval/<ad>.jsonl, logs/eval/<ad>.meta.json ve logs/eval/summary.csv yazılır.
Aynı ayarlarla tamamlanmış bir ölçüm tekrar çalıştırılırsa atlanır. Ollama'daki model yeniden
oluşturulduysa (özeti değiştiyse) atlanmaz. Yine de yeniden ölçmek için --fresh ekle.
"""
import argparse
import datetime
import json
import time

import common as c
import scoring


def few_shot_messages():
    """Eğitim bölmesinden 3 sabit örnek. Test bölmesinden ASLA örnek alınmaz."""
    msgs = []
    for r in c.read_jsonl(c.DATA_DIR / "few_shot.jsonl"):
        msgs.append({"role": "user", "content": c.user_prompt(r["problem"])})
        msgs.append({"role": "assistant", "content": r["solution"]})
    return msgs


def model_digest(name):
    """Ollama'daki modelin özeti. Model yeniden oluşturulunca değişir, eski ve yeni çıktılar karışmasın diye saklanır."""
    if name == "gold":
        return None
    import ollama
    try:
        for m in ollama.list()["models"]:
            n = m.get("model") or m.get("name")
            if n in (name, f"{name}:latest"):
                return m.get("digest")
    except Exception as e:
        raise SystemExit(f"Ollama'ya bağlanılamadı ({e}). Menü çubuğunda lama simgesi var mı? Yoksa: open -a Ollama")
    raise SystemExit(f"{name} adlı model Ollama'da yok. 'ollama list' ile adını kontrol et.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Ollama model adı, ya da boru hattı denemesi için 'gold'")
    ap.add_argument("--cond", required=True, choices=["zero", "few", "rag"])
    ap.add_argument("--split", default="val", choices=["val", "test", "fresh", "train"])
    ap.add_argument("--name", required=True, help="çıktı dosyasının adı")
    ap.add_argument("--max-tokens", type=int, default=900, help="yanıt için belirteç bütçesi (bütün koşullarda aynı)")
    ap.add_argument("--emb", default="bge-m3")
    ap.add_argument("--retrieval", default="hybrid", choices=["vector", "bm25", "hybrid"])
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="hızlı deneme için ilk N problem")
    ap.add_argument("--fresh", action="store_true", help="yarım kalan ölçümü yok say, baştan başla")
    a = ap.parse_args()

    questions = c.read_jsonl(c.DATA_DIR / f"questions_{a.split}.jsonl")
    if a.limit:
        questions = questions[:a.limit]
    settings = {"model": a.model, "cond": a.cond, "split": a.split, "max_tokens": a.max_tokens,
                "limit": a.limit or None, "k": a.k if a.cond == "rag" else None,
                "retrieval": a.retrieval if a.cond == "rag" else None, "emb": a.emb if a.cond == "rag" else None,
                "digest": model_digest(a.model)}

    c.OUT_DIR.mkdir(parents=True, exist_ok=True)
    final = c.OUT_DIR / f"{a.name}.jsonl"
    old_meta = scoring.load_meta(a.name)
    if final.exists() and not a.fresh and {k: old_meta.get(k) for k in settings} == settings:
        print(f"{a.name} aynı ayarlarla zaten tamamlanmış, atlanıyor. Yeniden ölçmek için komuta --fresh ekle.")
        scoring.print_report(a.name, c.read_jsonl(final), old_meta)
        return
    partial = c.OUT_DIR / f"{a.name}.partial.jsonl"
    partial_meta = c.OUT_DIR / f"{a.name}.partial.meta.json"
    done = {}
    if partial.exists() and not a.fresh:
        before = json.loads(partial_meta.read_text(encoding="utf-8")) if partial_meta.exists() else None
        if before != settings:
            raise SystemExit(f"{partial.name} başka ayarlarla başlamış bir ölçüm. "
                             "Aynı ayarlarla tekrar çalıştır ya da baştan başlamak için --fresh ekle.")
        done = {r["id"]: r for r in c.read_jsonl(partial)}
        print(f"Yarım kalan ölçüm bulundu. {len(done)} problem hazır, kalanlardan devam ediliyor.")
    else:
        partial.write_text("", encoding="utf-8")
        partial_meta.write_text(json.dumps(settings), encoding="utf-8")

    index = None
    if a.cond == "rag":
        from rag import Index
        index = Index(a.emb)
    shots = few_shot_messages() if a.cond == "few" else []
    options = {"temperature": 0, "seed": 0, "num_ctx": 8192, "num_predict": a.max_tokens}
    if a.model != "gold":
        import ollama

    try:
        with open(partial, "a", encoding="utf-8") as out:
            for i, q in enumerate(questions, 1):
                if q["id"] in done:
                    continue
                t0 = time.time()
                retrieved, context = [], ""
                if index:
                    items = index.retrieve(q["problem"], k=a.k, mode=a.retrieval)
                    retrieved = [x["id"] for x in items]
                    context = c.bank_context(items)
                messages = ([{"role": "system", "content": c.SYSTEM}] + shots +
                            [{"role": "user", "content": c.user_prompt(q["problem"], context)}])
                if a.model == "gold":
                    raw, tokens, reason, eval_ms, prompt_ms = f"Answer: {q['answer']}", 0, "stop", 0, 0
                else:
                    try:
                        res = ollama.chat(model=a.model, messages=messages, options=options)
                    except ollama.ResponseError as e:
                        # Ollama aynı belirteçleri art arda üreten, yani döngüye giren bir yanıtı
                        # "token repeat limit" hatasıyla durdurur. Bu modelin kendi hatasıdır.
                        # Yanıt verilmemiş sayılır, kesilenlere eklenir ve looped alanında işaretlenir.
                        if "repeat limit" not in str(e):
                            raise
                        res = None
                    if res is None:
                        raw, tokens, reason, eval_ms, prompt_ms = "", 0, "repeat_limit", 0, 0
                    else:
                        raw = res["message"]["content"]
                        tokens = res.get("eval_count") or 0
                        reason = res.get("done_reason")
                        eval_ms = (res.get("eval_duration") or 0) / 1e6
                        prompt_ms = (res.get("prompt_eval_duration") or 0) / 1e6
                row = {"id": q["id"], "source": q["source"], "problem": q["problem"], "gold": q["answer"],
                       "raw": raw, "tokens": tokens, "done_reason": reason,
                       # "length" = belirteç bütçesi doldu, "repeat_limit" = Ollama döngüyü durdurdu
                       "truncated": (reason in ("length", "repeat_limit")) if reason else None,
                       "looped": reason == "repeat_limit",
                       "eval_ms": round(eval_ms), "prompt_ms": round(prompt_ms),
                       "seconds": round(time.time() - t0, 2), "retrieved": retrieved}
                scoring.grade(row)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                done[q["id"]] = row
                n_ok = sum(r["ok"] for r in done.values())
                n_cut = sum(bool(r.get("truncated")) for r in done.values())
                print(f"\r{len(done)}/{len(questions)}  doğru {n_ok}  kesilen {n_cut}", end="", flush=True)
    except KeyboardInterrupt:
        print(f"\nDurduruldu. {len(done)} problem kaydedildi. Aynı komutu tekrar çalıştırırsan kaldığı yerden devam eder.")
        raise SystemExit(1)
    except Exception as e:
        print(f"\nHata: {e}\n{len(done)} problem kaydedildi. Ollama'nın açık olduğuna bak "
              "(menü çubuğunda lama simgesi) ve aynı komutu tekrar çalıştır, kaldığı yerden devam eder.")
        raise SystemExit(1)
    print()

    rows = [done[q["id"]] for q in questions]
    c.write_jsonl(final, rows)
    meta = dict(settings, name=a.name, n=len(rows), options=options,
                finished=datetime.datetime.now().isoformat(timespec="minutes"),
                minutes=round(sum(r["seconds"] for r in rows) / 60, 1))
    (c.OUT_DIR / f"{a.name}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    partial.unlink()
    partial_meta.unlink()
    scoring.print_report(a.name, rows, meta)
    n_loop = sum(bool(r.get("looped")) for r in rows)
    if n_loop:
        print(f"  {n_loop} yanıt döngüye girdiği için Ollama tarafından durduruldu, kesilenlere sayıldı")
    scoring.rebuild_summary()


if __name__ == "__main__":
    main()
