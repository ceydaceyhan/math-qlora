"""Ölçüm çıktılarını puanlar ve özetler. eval.py, rescore.py ve compare.py bunu kullanır."""
import csv
import json
import random

import common as c

COLUMNS = ["name", "model", "cond", "split", "n", "max_tokens", "accuracy", "ci_low", "ci_high",
           "parsed_rate", "answer_line_rate", "truncated_rate", "mean_tokens", "gen_tok_s", "minutes"]


def grade(row):
    """Ham model çıktısından yanıtı yeniden ayıklar ve doğru mu diye bakar. Satırı yerinde günceller."""
    pred, source = c.extract_answer_with_source(row.get("raw", ""))
    parsed = pred is not None and c.to_number(pred, lenient=True) is not None
    row["pred"] = pred
    row["answer_source"] = source
    row["parsed"] = parsed
    row["ok"] = bool(parsed and c.equivalent(pred, row["gold"], lenient=True))
    row["has_answer_line"] = bool(parsed and source == "answer_line")
    return row


def bootstrap_ci(flags, n=1000, seed=0):
    """Yüzde 95 güven aralığı: test kümesini n kez yeniden örnekleyip doğruluğu tekrar hesaplar."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(flags, k=len(flags))) / len(flags) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def metrics(rows):
    flags = [int(r["ok"]) for r in rows]
    lo, hi = bootstrap_ci(flags)
    known_cut = [int(r["truncated"]) for r in rows if r.get("truncated") is not None]
    timed = [r for r in rows if r.get("tokens") and r.get("eval_ms")]
    speeds = [r["tokens"] / (r["eval_ms"] / 1000) for r in timed]
    quarter = max(1, len(speeds) // 4)
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(int(r["ok"]))
    return {
        "n": len(rows),
        "accuracy": _mean(flags), "ci_low": lo, "ci_high": hi,
        "parsed_rate": _mean([int(r.get("parsed", False)) for r in rows]),
        "answer_line_rate": _mean([int(r.get("has_answer_line", False)) for r in rows]),
        # Kesilme yalnızca bütün satırlarda biliniyorsa raporlanır (ilk sürümün çıktılarında bilinmiyor).
        "truncated_rate": _mean(known_cut) if len(known_cut) == len(rows) else None,
        "mean_tokens": _mean([r["tokens"] for r in rows if r.get("tokens")]),
        "gen_tok_s": sum(r["tokens"] for r in timed) / (sum(r["eval_ms"] for r in timed) / 1000) if timed else None,
        "speed_first": _mean(speeds[:quarter]) if len(speeds) >= 8 else None,
        "speed_last": _mean(speeds[-quarter:]) if len(speeds) >= 8 else None,
        "minutes": sum(r["seconds"] for r in rows) / 60 if all("seconds" in r for r in rows) else None,
        "by_source": by_source,
    }


def _pct(x):
    return "-" if x is None else f"%{100 * x:.1f}"


def print_report(name, rows, meta=None):
    meta = meta or {}
    m = metrics(rows)
    print(f"{name}: doğruluk {_pct(m['accuracy'])}  (yüzde 95 güven aralığı "
          f"{100 * m['ci_low']:.1f} - {100 * m['ci_high']:.1f}), {m['n']} problem")
    line = f"  okunabilir yanıt {_pct(m['parsed_rate'])}   Answer satırıyla biten {_pct(m['answer_line_rate'])}"
    if m["truncated_rate"] is not None:
        line += f"   belirteç sınırına takılıp kesilen {_pct(m['truncated_rate'])}"
    print(line)
    minutes = m["minutes"] if m["minutes"] is not None else meta.get("minutes")
    parts = []
    if minutes is not None:
        parts.append(f"süre {minutes:.1f} dk")
    if m["mean_tokens"]:
        parts.append(f"ortalama {m['mean_tokens']:.0f} belirteç")
    if m["gen_tok_s"]:
        parts.append(f"üretim hızı {m['gen_tok_s']:.1f} belirteç/sn")
    if m["speed_first"]:
        parts.append(f"(ilk çeyrekte {m['speed_first']:.1f}, son çeyrekte {m['speed_last']:.1f})")
    if parts:
        print("  " + "   ".join(parts))
    for source, xs in sorted(m["by_source"].items()):
        print(f"  {source:32s} {sum(xs):3d}/{len(xs):3d}")


def load_meta(name):
    path = c.OUT_DIR / f"{name}.meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def result_files():
    """logs/eval/ içindeki ölçüm dosyaları, çalıştırılma sırasıyla. Yarım kalanlar ve unutma testi hariç."""
    found = []
    if not c.OUT_DIR.exists():
        return found
    for path in sorted(c.OUT_DIR.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
        if path.name.endswith(".partial.jsonl"):
            continue
        rows = c.read_jsonl(path)
        if rows and "gold" in rows[0]:
            found.append((path, rows))
    return found


def rebuild_summary():
    """logs/eval/summary.csv dosyasını logs/eval/ içindeki bütün ölçümlerden baştan üretir."""

    def fmt(x, scale=100):
        return "" if x is None else f"{scale * x:.1f}"

    table = []
    for path, rows in result_files():
        meta, m = load_meta(path.stem), metrics(rows)
        minutes = m["minutes"] if m["minutes"] is not None else meta.get("minutes")
        table.append([path.stem, meta.get("model", ""), meta.get("cond", ""), meta.get("split", ""), m["n"],
                      meta.get("max_tokens", ""), fmt(m["accuracy"]), fmt(m["ci_low"]), fmt(m["ci_high"]),
                      fmt(m["parsed_rate"]), fmt(m["answer_line_rate"]), fmt(m["truncated_rate"]),
                      fmt(m["mean_tokens"], 1), fmt(m["gen_tok_s"], 1), fmt(minutes, 1)])
    with open(c.OUT_DIR / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(table)
    return table
