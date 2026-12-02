"""2. hafta: getirme ölçümü için 60 sorguluk şablon dosyası hazırlar.

  python src/make_retrieval_set.py     ->  retrieval/queries.jsonl

Bankadan 60 problem seçer. Her satırda "original" bankadaki problemdir, "query" boştur.
"query" alanını SEN dolduracaksın: aynı problemi kendi cümlelerinle ve farklı sayılarla yeniden yaz.
Ölçümde bu sorgu sorulur ve getirmenin kaynak problemi bulup bulmadığına bakılır.
"""
import random

import common as c

path = c.ROOT / "retrieval" / "queries.jsonl"
if path.exists():
    raise SystemExit("retrieval/queries.jsonl zaten var. Üzerine yazmamak için durdum.")
bank = c.read_jsonl(c.DATA_DIR / "bank.jsonl")
picked = random.Random(7).sample(bank, min(60, len(bank)))
c.write_jsonl(path, [{"source_id": x["id"], "original": x["problem"], "query": ""} for x in picked])
print(f"{len(picked)} satır yazıldı. Şimdi dosyayı aç ve her satırın query alanını doldur.")
