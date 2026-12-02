"""İki ölçümü aynı problemler üzerinde karşılaştırır.

  python src/compare.py val_zero val_zero_2048
  python src/compare.py test_zero test_qlora

Yalnızca iki ölçümde de bulunan problemlere bakar ve hangilerinin birinde doğru, öbüründe
yanlış olduğunu sayar. Raporda "ince ayar 23 problemi düzeltti, 6'sını bozdu" gibi yazmak için
bu sayılar kullanılır. McNemar kesin testi, farkın tesadüf olma olasılığını verir.
"""
import math
import sys

import common as c

if len(sys.argv) != 3:
    raise SystemExit("Kullanım: python src/compare.py <birinci ölçüm> <ikinci ölçüm>")
name_a, name_b = sys.argv[1], sys.argv[2]
ra = {r["id"]: r for r in c.read_jsonl(c.OUT_DIR / f"{name_a}.jsonl")}
rb = {r["id"]: r for r in c.read_jsonl(c.OUT_DIR / f"{name_b}.jsonl")}
common = [i for i in ra if i in rb]
if not common:
    raise SystemExit("İki ölçümün ortak problemi yok.")

both = sum(ra[i]["ok"] and rb[i]["ok"] for i in common)
only_a = [i for i in common if ra[i]["ok"] and not rb[i]["ok"]]
only_b = [i for i in common if rb[i]["ok"] and not ra[i]["ok"]]
neither = len(common) - both - len(only_a) - len(only_b)

print(f"Ortak problem sayısı {len(common)}")
print(f"  {name_a}: {both + len(only_a)} doğru   {name_b}: {both + len(only_b)} doğru")
print(f"  ikisinde de doğru {both}   yalnızca {name_a} doğru {len(only_a)}   "
      f"yalnızca {name_b} doğru {len(only_b)}   ikisinde de yanlış {neither}")
for name, rows in ((name_a, ra), (name_b, rb)):
    cut = [rows[i].get("truncated") for i in common]
    if all(x is not None for x in cut):
        print(f"  {name}: {sum(cut)} yanıt belirteç sınırına takılıp kesildi")

changed = len(only_a) + len(only_b)
if changed:
    k = min(len(only_a), len(only_b))
    p = min(1.0, 2 * sum(math.comb(changed, j) for j in range(k + 1)) / 2 ** changed)
    print(f"  McNemar kesin testi p = {p:.3f}. Değer 0,05'ten küçükse fark tesadüfle açıklanamayacak kadar büyük.")
for label, ids in ((f"yalnızca {name_a} doğru", only_a), (f"yalnızca {name_b} doğru", only_b)):
    if ids:
        print(f"  {label}: {', '.join(ids)}")
