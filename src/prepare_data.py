"""1. hafta: veri setini süzer, böler ve eğitim dosyalarını yazar.

  python src/prepare_data.py
  python src/prepare_data.py --max-solution 2000 --train 1000     (eşikleri değiştirmek için)

Çıktılar  data/train.jsonl, data/val.jsonl          eğitim biçimi (prompt / completion)
          data/questions_{val,test}.jsonl           ölçüm için problemler ve doğru yanıtlar
          data/bank.jsonl                           getirme için çözüm bankası
          data/few_shot.jsonl                       birkaç örnekli koşulun 3 sabit örneği
"""
import argparse
import collections
import random
import re

import common as c
from inspect_data import load_rows


# Çözüm üretilirken modelin yazdığı, matematiğe katkısı olmayan cümleler. Eğitim örneğinden silinir.
_META_OPEN = re.compile(r"[ \t]*Here(?: is|'s) (?:the|a|our) [^.:\n]{0,60}?solution[^.:\n]{0,40}[.:]", re.I)
_META_CLOSE = re.compile(r"(?:^[ \t]*|(?<=[.!?])[ \t]+)This (?:\w+ ){0,3}solution "
                         r"(?:provides|presents|covers|shows|ensures|gives|outlines)[^\n]*", re.I | re.M)


def clean_solution(sol):
    """ "Here is the clean version of the final correct solution:" gibi cümleleri siler.
    Süzme ve bölme bittikten sonra uygulanır, bu yüzden hangi problemin hangi bölmeye düştüğünü değiştirmez."""
    out = _META_CLOSE.sub("", _META_OPEN.sub("", sol))
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def template_key(problem):
    """Yalnızca sayıları farklı olan problemler aynı anahtarı alır. Aynı anahtar tek bölmede kalır."""
    text = re.sub(r"\d+", "#", problem.lower())
    return re.sub(r"[^a-z#\\]+", "", text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="çevrimdışı deneme için jsonl dosyası")
    ap.add_argument("--max-problem", type=int, default=700)
    ap.add_argument("--min-solution", type=int, default=150)
    ap.add_argument("--max-solution", type=int, default=2500)
    ap.add_argument("--max-bank-solution", type=int, default=1500)
    ap.add_argument("--train", type=int, default=1200)
    ap.add_argument("--val", type=int, default=150)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--bank", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()

    rows = load_rows(a.local)
    stage = collections.OrderedDict()
    stage["ham satır"] = len(rows)
    kept, raw_len = [], {}
    counts = collections.Counter()
    for i, r in enumerate(rows):
        sol = c.split_solution(r["generated_solution"])
        if sol is None:
            continue
        counts["iz"] += 1
        gold = c.to_number(r["expected_answer"])
        if gold is None or gold.is_infinite:
            continue
        counts["sayi"] += 1
        # Doğrulama: çözümün sonundaki \boxed yanıtı beklenen yanıtla aynı olmalı.
        boxed = c.last_boxed(sol)
        if not boxed or not c.equivalent(boxed, r["expected_answer"]):
            continue
        counts["tutarli"] += 1
        if len(r["problem"]) > a.max_problem or not a.min_solution <= len(sol) <= a.max_solution:
            continue
        counts["uzunluk"] += 1
        answer = c.clean_answer(r["expected_answer"])
        clean = clean_solution(sol)
        counts["temizlenen"] += clean != sol
        raw_len[f"omr-{i:05d}"] = len(f"{sol}\nAnswer: {answer}")  # banka ve örnek seçimi temizlik öncesi uzunluğa bakar
        kept.append({"id": f"omr-{i:05d}", "source": r["problem_source"], "problem": r["problem"].strip(),
                     "solution": f"{clean}\nAnswer: {answer}", "answer": answer})
    stage["düşünme izi ayrılabilen"] = counts["iz"]
    stage["yanıtı sayı olan"] = counts["sayi"]
    stage["çözümü yanıtla tutarlı"] = counts["tutarli"]
    stage["uzunluk sınırına uyan"] = counts["uzunluk"]
    print(f"Üretimden kalma bir cümlesi silinen çözüm: {counts['temizlenen']}")

    groups = collections.defaultdict(list)
    for r in kept:
        groups[template_key(r["problem"])].append(r)
    stage["farklı problem kalıbı"] = len(groups)
    for name, n in stage.items():
        print(f"{name:28s} {n:6d}")

    # Her kalıptan tek problem alınır, kalıplar karıştırılıp bölmelere dağıtılır.
    rng = random.Random(a.seed)
    uniq = [g[0] for g in groups.values()]
    rng.shuffle(uniq)
    want = {"test": a.test, "val": a.val, "train": a.train}
    need = sum(want.values())
    if len(uniq) < need:
        scale = len(uniq) / (need + a.bank)
        want = {k: int(v * scale) for k, v in want.items()}
        print(f"\nUYARI: {need} problem gerekiyordu, {len(uniq)} var. Bölmeler küçültüldü: {want}")
    parts, pos = {}, 0
    for name, n in want.items():
        parts[name] = uniq[pos:pos + n]
        pos += n
    # Banka: kalan problemlerden çözümü kısa olanlar. Eğitimde ve testte hiç kullanılmaz.
    rest = [r for r in uniq[pos:] if raw_len[r["id"]] <= a.max_bank_solution]
    parts["bank"] = rest[:a.bank]

    keys = {name: {template_key(r["problem"]) for r in items} for name, items in parts.items()}
    names = list(keys)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            assert not keys[x] & keys[y], f"SIZINTI: {x} ile {y} aynı kalıbı paylaşıyor"

    def example(r):
        return {"prompt": [{"role": "system", "content": c.SYSTEM},
                           {"role": "user", "content": c.user_prompt(r["problem"])}],
                "completion": [{"role": "assistant", "content": r["solution"]}], "id": r["id"]}

    c.write_jsonl(c.DATA_DIR / "train.jsonl", [example(r) for r in parts["train"]])
    c.write_jsonl(c.DATA_DIR / "val.jsonl", [example(r) for r in parts["val"]])
    c.write_jsonl(c.DATA_DIR / "questions_val.jsonl", parts["val"])
    c.write_jsonl(c.DATA_DIR / "questions_test.jsonl", parts["test"])
    c.write_jsonl(c.DATA_DIR / "questions_train.jsonl", parts["train"])
    c.write_jsonl(c.DATA_DIR / "bank.jsonl", parts["bank"])
    shots = sorted(parts["train"], key=lambda r: raw_len[r["id"]])[:3]  # temizlik öncesi uzunluk, seçim değişmesin
    c.write_jsonl(c.DATA_DIR / "few_shot.jsonl", shots)

    print()
    for name, items in parts.items():
        by = collections.Counter(r["source"] for r in items)
        avg = sum(len(r["solution"]) for r in items) / max(1, len(items))
        print(f"{name:6s} {len(items):5d} problem, ortalama çözüm {avg:5.0f} karakter, kaynaklar {dict(by.most_common(5))}")
    print("Bölmeler arasında ortak problem kalıbı yok.")


if __name__ == "__main__":
    main()
