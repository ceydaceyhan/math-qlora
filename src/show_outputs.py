"""Bir ölçümün çıktılarını okunur biçimde gösterir.

  python src/show_outputs.py ilk_20                          # her problem için iki satır
  python src/show_outputs.py ilk_20 --wrong                  # yalnızca yanlışlar
  python src/show_outputs.py ilk_20 --cut                    # yalnızca belirteç sınırına takılıp kesilenler
  python src/show_outputs.py test_qlora_rag --wrong --full > hatalar.txt     # tam metinle, dosyaya
"""
import argparse

import common as c

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--wrong", action="store_true", help="yalnızca yanlış yanıtlar")
ap.add_argument("--cut", action="store_true", help="yalnızca kesilen yanıtlar")
ap.add_argument("--full", action="store_true", help="problemi ve modelin bütün çıktısını da yaz")
a = ap.parse_args()

rows = c.read_jsonl(c.OUT_DIR / f"{a.name}.jsonl")
shown = 0
for r in rows:
    if a.wrong and r["ok"]:
        continue
    if a.cut and not r.get("truncated"):
        continue
    shown += 1
    cut = {True: "kesildi", False: "tamamlandı", None: "kesilme bilinmiyor"}[r.get("truncated")]
    tokens = f"{r['tokens']} belirteç" if r.get("tokens") else "belirteç bilinmiyor"
    print(f"{'DOĞRU ' if r['ok'] else 'YANLIŞ'} {r['id']} ({r['source']})")
    print(f"       doğru yanıt {r['gold']}   model {r.get('pred')!r} [{r.get('answer_source') or 'yanıt bulunamadı'}]"
          f"   {tokens}, {cut}, {len(r['raw'])} karakter")
    if a.full:
        print("PROBLEM:", r["problem"])
        print("MODELİN ÇIKTISI:")
        print(r["raw"])
        if r.get("retrieved"):
            print("GETİRİLEN PROBLEMLER:", ", ".join(r["retrieved"]))
        print("=" * 70)
    else:
        print(f"       son kısım ...{' '.join(r['raw'][-150:].split())}")
print(f"\n{shown} satır gösterildi. Dosyada {len(rows)} problem, {sum(r['ok'] for r in rows)} doğru.")
