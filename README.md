# Adım adım matematik çözücü

Large Language Models dersi final projesi. İngilizce bir matematik problemini kısa adımlarla çözüp
`Answer: <sonuç>` satırıyla bitiren model.

- Veri seti: unsloth/OpenMathReasoning-mini (nvidia/OpenMathReasoning alt kümesi, CC BY 4.0)
- Temel model: Qwen/Qwen3-4B-Instruct-2507
- Yöntem: QLoRA ince ayarı ve çözülmüş benzer problemleri getirme (RAG)
- Ölçüt: son yanıt doğruluğu, SymPy ile sayısal eşdeğerlik

## Klasörler

- `src/` betikler
- `data/` `prepare_data.py` ve `make_fresh.py` çıktıları
- `retrieval/queries.jsonl` getirme ölçümü için elle yazılan 60 sorgu
- `general/questions.jsonl` unutma testi için 40 alan dışı soru
- `outputs/` her ölçümün ham model çıktıları ve `summary.csv`
- `runs/` eğitim kayıtları (kayıp eğrisi, en yüksek bellek, ayarlar)

## Çalıştırma sırası

```
python src/inspect_data.py                                  # veri setini indir, içine bak
python src/prepare_data.py                                  # süz, böl, eğitim dosyalarını yaz
python src/make_fresh.py                                    # 50 taze test problemi üret
python src/eval.py --model gold --cond zero --split fresh --name deneme
python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond zero --split val --name val_zero
python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond few  --split val --name val_few
python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond zero --split val --limit 50 --max-tokens 2048 --name val_zero_2048
python src/make_retrieval_set.py                            # sonra retrieval/queries.jsonl dosyasını elle doldur
python src/rag.py --emb bge-m3                              # getirme ölçümü
python src/eval.py --model qwen3:4b-instruct-2507-q4_K_M --cond rag  --split val --name val_rag
python src/train_qlora.py --rank 16 --epochs 2 --seed 42    # Colab'de
python src/merge.py runs/r16_e2_s42/adapter                 # Mac'te
python src/eval.py --model mathci --cond zero --split test --name test_qlora
python src/eval_general.py --model mathci --name genel_qlora
```

## Yardımcı betikler

```
python src/rescore.py                        # bütün ölçümleri güncel denetleyiciyle yeniden puanla
python src/show_outputs.py val_zero --wrong  # yanlış yanıtları oku
python src/compare.py val_zero val_few       # iki ölçümü aynı problemler üzerinde karşılaştır
```

Bütün koşullarda yanıt için aynı belirteç bütçesi kullanılır (900). Bütçe dolduğu için yarıda
kalan yanıtlar `truncated` alanında işaretlenir ve özet tabloda ayrı sütunda raporlanır.

`eval.py` yarıda kesilirse aynı komutu tekrar çalıştır, kaldığı yerden devam eder.
