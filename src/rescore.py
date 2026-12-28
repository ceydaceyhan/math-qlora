"""Eski ölçüm çıktılarını güncel yanıt ayıklayıcıyla yeniden puanlar. Modeli yeniden çalıştırmaz.

  python src/rescore.py            # logs/eval/ içindeki bütün ölçümler
  python src/rescore.py ilk_20     # yalnızca biri

Yanıt ayıklayıcı ya da denetleyici değiştiğinde bunu çalıştır. logs/eval/summary.csv de baştan yazılır.
"""
import csv
import json
import os
import sys

import common as c
import scoring


def migrate_legacy():
    """İlk sürümün yazdığı summary.csv satırlarından eksik .meta.json dosyalarını üretir."""
    path = c.OUT_DIR / "summary.csv"
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows or "max_tokens" in rows[0]:
        return
    for r in rows:
        meta_path = c.OUT_DIR / f"{r['name']}.meta.json"
        if (c.OUT_DIR / f"{r['name']}.jsonl").exists() and not meta_path.exists():
            meta = {"model": r["model"], "cond": r["cond"], "split": r["split"], "max_tokens": 900,
                    "name": r["name"], "minutes": float(r["minutes"]) if r.get("minutes") else None,
                    "legacy": True}
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    names = sys.argv[1:]
    migrate_legacy()
    files = scoring.result_files()
    if names:
        files = [(p, rows) for p, rows in files if p.stem in names]
        missing = set(names) - {p.stem for p, _ in files}
        if missing:
            print("Bulunamadı:", ", ".join(sorted(missing)))
    for path, rows in files:
        before = sum(bool(r.get("ok")) for r in rows)
        for r in rows:
            scoring.grade(r)
        after = sum(r["ok"] for r in rows)
        stat = path.stat()
        c.write_jsonl(path, rows)
        os.utime(path, (stat.st_atime, stat.st_mtime))  # özet tablodaki sıra bozulmasın
        print(f"{path.stem}: önceki puanlamada {before}/{len(rows)} doğru, şimdi {after}/{len(rows)}")
        scoring.print_report(path.stem, rows, scoring.load_meta(path.stem))
        print()
    scoring.rebuild_summary()
    print("logs/eval/summary.csv yeniden yazıldı.")


if __name__ == "__main__":
    main()
