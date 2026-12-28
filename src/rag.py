"""2. hafta: çözüm bankasını dizinler ve bir probleme en çok benzeyen çözülmüş problemleri getirir.

Dizin kur + getirmeyi ölç:  python src/rag.py --emb bge-m3
Ölçüm için retrieval/queries.jsonl dosyasındaki elle yazılmış sorgular kullanılır.
Üç yöntem karşılaştırılır:  vector (anlam), bm25 (kelime), hybrid (ikisinin birleşimi)
"""
import argparse
import re

import chromadb
from rank_bm25 import BM25Okapi

import common as c


def tokens(text):
    """BM25 için kelimelere ayırır. LaTeX komut adları (frac, sqrt, binom) ve sayılar da kelime sayılır."""
    return re.findall(r"[a-z]+|\d+", text.lower())


def ollama_embed(model):
    import ollama

    def fn(texts):
        out = []
        for i in range(0, len(texts), 32):  # büyük bankada tek istekte zaman aşımı olmasın
            out += ollama.embed(model=model, input=texts[i:i + 32])["embeddings"]
        return out
    return fn


class Index:
    def __init__(self, emb_model="bge-m3", embed_fn=None, path=None):
        self.items = c.read_jsonl(c.DATA_DIR / "bank.jsonl")
        self.embed = embed_fn or ollama_embed(emb_model)
        # Dizinleme ve sorgulama AYNI gömme modeliyle yapılır, o yüzden koleksiyon adı modele bağlı.
        name = "bank_" + re.sub(r"[^a-zA-Z0-9]", "_", emb_model)
        client = chromadb.PersistentClient(path=str(path or c.ROOT / "index"))
        self.col = client.get_or_create_collection(name)
        ids = [x["id"] for x in self.items]
        if sorted(self.col.get()["ids"]) != sorted(ids):  # banka değiştiyse baştan kur
            client.delete_collection(name)
            self.col = client.get_or_create_collection(name)
            print(f"{len(ids)} problem gömülüyor, birkaç dakika sürebilir...")
            vecs = self.embed([x["problem"] for x in self.items])
            for i in range(0, len(ids), 500):
                self.col.add(ids=ids[i:i + 500], embeddings=vecs[i:i + 500],
                             documents=[x["problem"] for x in self.items[i:i + 500]],
                             metadatas=[{"source": x["source"]} for x in self.items[i:i + 500]])
        self.pos = {x["id"]: i for i, x in enumerate(self.items)}
        self.bm25 = BM25Okapi([tokens(x["problem"]) for x in self.items])

    def ranking(self, q, mode="hybrid", n=20):
        if mode in ("vector", "hybrid"):
            res = self.col.query(query_embeddings=self.embed([q]), n_results=min(n, len(self.items)))
            dense = [self.pos[i] for i in res["ids"][0]]
        if mode in ("bm25", "hybrid"):
            scores = self.bm25.get_scores(tokens(q))
            sparse = sorted(range(len(self.items)), key=lambda i: -scores[i])[:n]
        if mode == "vector":
            return dense
        if mode == "bm25":
            return sparse
        fused = {}  # karşılıklı sıra birleştirme
        for ranked in (dense, sparse):
            for rank, i in enumerate(ranked):
                fused[i] = fused.get(i, 0) + 1 / (60 + rank)
        return sorted(fused, key=lambda i: -fused[i])

    def retrieve(self, q, k=3, mode="hybrid"):
        return [self.items[i] for i in self.ranking(q, mode)[:k]]


def evaluate(index, queries, k, mode):
    """Recall@k: kaynak problem ilk k sonuçta mı. MRR: kaynak problemin sırasının tersi, ortalama."""
    hit = mrr = 0.0
    for q in queries:
        got = [index.items[i]["id"] for i in index.ranking(q["query"], mode, n=20)]
        hit += q["source_id"] in got[:k]
        mrr += 1 / (got.index(q["source_id"]) + 1) if q["source_id"] in got else 0
    return hit / len(queries), mrr / len(queries)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="bge-m3", help="Ollama gömme modeli")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    idx = Index(a.emb)
    path = c.ROOT / "retrieval" / "queries.jsonl"
    queries = [q for q in c.read_jsonl(path) if q.get("query", "").strip()] if path.exists() else []
    print(f"gömme modeli {a.emb}, bankada {len(idx.items)} problem, {len(queries)} sorgu, k={a.k}")
    if not queries:
        raise SystemExit("retrieval/queries.jsonl içinde doldurulmuş sorgu yok. Önce make_retrieval_set.py çalıştır.")
    print(f"{'yöntem':8s} {'Recall@k':>9s} {'MRR':>6s}")
    results = []
    for mode in ("vector", "bm25", "hybrid"):
        r, m = evaluate(idx, queries, a.k, mode)
        print(f"{mode:8s} {r:9.3f} {m:6.3f}")
        results.append({"method": mode, "recall_at_k": r, "mrr": m})
    # Rapordaki getirme tablosu bu dosyadan üretilir (src/generate_figures.py).
    log = {"embedding_model": a.emb, "k": a.k, "bank_size": len(idx.items), "queries": len(queries),
           "results": results, "finished": __import__("datetime").datetime.now().isoformat(timespec="minutes")}
    out = c.LOG_DIR / "retrieval" / (re.sub(r"[^a-zA-Z0-9]", "_", a.emb) + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(__import__("json").dumps(log, indent=1), encoding="utf-8")
    print(f"sonuç {out.relative_to(c.ROOT)} dosyasına yazıldı")
