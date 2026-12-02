"""1. hafta: veri setini indirir ve içine bakar. Hiçbir dosya yazmaz, yalnızca rapor basar.

  python src/inspect_data.py

Çıktının tamamını sakla. Süzme eşiklerini bu sayılara göre ayarlayacağız.
"""
import collections
import statistics
import sys

import common as c


def load_rows(local=None):
    """Veri setini satır satır verir. local verilirse o jsonl dosyasını okur (çevrimdışı deneme için)."""
    if local:
        return c.read_jsonl(local)
    from datasets import load_dataset
    return load_dataset(c.DATASET, split="cot")


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


if __name__ == "__main__":
    rows = load_rows(sys.argv[1] if len(sys.argv) > 1 else None)
    n = len(rows)
    print(f"Satır sayısı: {n}")
    print("Sütunlar:", list(rows[0].keys()))
    for col in ("problem_type", "problem_source", "generation_model", "pass_rate_72b_tir", "inference_mode"):
        print(f"\n{col}:")
        for value, count in collections.Counter(r[col] for r in rows).most_common(8):
            print(f"  {count:6d}  {value}")

    has_think = numeric = boxed_ok = 0
    sol_len, prob_len, unparsed = [], [], []
    for r in rows:
        sol = c.split_solution(r["generated_solution"])
        prob_len.append(len(r["problem"]))
        if sol is None:
            continue
        has_think += 1
        sol_len.append(len(sol))
        gold = c.to_number(r["expected_answer"])
        if gold is None:
            if len(unparsed) < 12:
                unparsed.append(r["expected_answer"][:70])
            continue
        numeric += 1
        boxed = c.last_boxed(sol)
        boxed_ok += bool(boxed and c.equivalent(boxed, r["expected_answer"]))

    print(f"\nDüşünme izi (</think>) olan satır: {has_think} (%{100 * has_think / n:.1f})")
    print(f"Yanıtı sayıya çevrilebilen satır: {numeric} (%{100 * numeric / n:.1f})")
    print(f"  bunlardan çözümdeki \\boxed yanıtı beklenen yanıtla tutan: {boxed_ok}")
    print("\nUzunluklar (karakter)        ortanca   %75   %90   en uzun")
    print(f"  problem                    {statistics.median(prob_len):7.0f} {pct(prob_len, .75):5d} {pct(prob_len, .9):5d} {max(prob_len):7d}")
    if sol_len:
        print(f"  yazılı çözüm (iz atılmış)  {statistics.median(sol_len):7.0f} {pct(sol_len, .75):5d} {pct(sol_len, .9):5d} {max(sol_len):7d}")
        for limit in (1500, 2000, 2500, 3000, 4000):
            print(f"  çözümü {limit} karakterden kısa olan: {sum(x <= limit for x in sol_len)}")
    print("\nSayıya çevrilemeyen yanıt örnekleri:")
    for u in unparsed:
        print("  ", u)
    r = rows[0]
    print("\nİlk satır\nPROBLEM:", r["problem"][:300], "\nYANIT:", r["expected_answer"])
    sol = c.split_solution(r["generated_solution"]) or ""
    print("YAZILI ÇÖZÜM (ilk 600 karakter):", sol[:600])
