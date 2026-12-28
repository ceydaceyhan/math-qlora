# 50 örneklik kalite kontrolü

Tarih 2 Aralık 2026. Örnekler `data/train.jsonl` içinden `random.Random(1)` ile seçildi. Çıktı `kalite_kontrol.txt` dosyasında. Her örnekte üç şeye baktım. Çözüm problemi gerçekten çözüyor mu, son satırdaki yanıt çözümdeki sonuçla aynı mı, düşünme izinden kalma cümle var mı.

## Sonuç

Son satırdaki yanıt 50 örneğin hepsinde çözümün kutu içindeki sonucuyla aynı. Bunu elle okudum, bir de betikle kutu ile `Answer` satırını SymPy ile karşılaştırarak doğruladım. Yalnızca omr-07091'de yazım farklı. Kutuda 1/4, son satırda 0.25 var, değer aynı.

Düşünme izinden kalma cümle ("Okay", "Wait", "let me" gibi) hiçbir örnekte yok.

Üç örnekte üretimden kalma bir cümle var. Matematiği bozmuyor ama model bu kalıbı öğrenip her yanıtın başına ekleyebilir.

- omr-07091 `Here is the clean version of the final correct solution:` diye açılıyor.
- omr-06465 `Here is the clean and detailed solution:` diye açılıyor.
- omr-18334 `This solution provides the exact steps and calculations ...` diye bitiyor.

On örnekte sonuç doğru ama gerekçe eksik ya da hatalı.

- omr-11064 iki çemberin iki noktada kesiştiğini merkezler arası uzaklık yarıçapların toplamına eşit diye açıklıyor. Bu durumda çemberler teğet olur.
- omr-12906 uzunluk ile genişliği eşit varsayıyor, "sonra doğrulanacak" diyor ama yalnızca yüzey alanını doğruluyor.
- omr-03402 s için -2 ile 4 arasını deneyip başka çözüm olmadığına karar veriyor.
- omr-12431 2'nin mertebesinin tam 2(n-1) olması gerektiğini söylüyor. Mertebe yalnızca 2(n-1)'i böler.
- omr-00576 başka çözüm olmadığını göstermek için gerekçesiz bir denklem kuruyor (2x(1-x) = 1).
- omr-02950 p > 7 için "asal çıkması pek olası değil" deyip geçiyor.
- omr-10271 en küçük değeri iki noktayı deneyerek buluyor.
- omr-06244 a < 503 olamayacağını göstermeden söylüyor.
- omr-06118 253'ün yettiğini göstermiyor.
- omr-06160 her rengin tam iki öğrencide olduğunu varsayıyor. Alt sınır için Cauchy-Schwarz gerekir (1332² / 2664 = 666).

Elle kontrol ettiğim hesaplar doğru çıktı. Bunlar arasında !9 = 133496, 23 × 87 = 2001, 23 × 97 = 2231, 300300'ün asal çarpanları ve omr-02148'deki x³ katsayısı (6) var.

## Karar

Programda tanımladığımız iki sorun türü (yanıt uyuşmazlığı ve düşünme izi) 50 örnekte sıfır çıktı. Eşik 5 olduğu için süzme sıkılaştırılmadı.

Üretimden kalan cümleleri silen bir temizlik adımı `prepare_data.py`'ye eklendi (güncelleme 3). Süzme ve bölme bittikten sonra çalışıyor. Hangi problemin eğitimde, doğrulamada, testte ya da bankada olduğu değişmiyor, yalnızca çözüm metinleri kısalıyor.

Gerekçesi zayıf çözümler bırakıldı. Bunları ayıklamak için her çözümü elle ya da daha güçlü bir modelle denetlemek gerekir, bu projenin süresine sığmıyor. Raporda sınırlılık olarak yazılacak. Model ince ayardan sonra bazen gerekçesiz "deneyip geçme" tarzını öğrenebilir, hata analizinde buna bakılacak.

omr-18334'teki doğru yanıt (0.0003) tablodan okunmuş yuvarlanmış bir değer. Gerçek olasılık 0.00032 civarı. Model daha hassas bir sayı yazarsa eski puanlama bunu yanlış sayıyordu. Güncelleme 3 ile doğru yanıt en az üç ondalık basamaklı bir sayıysa, modelin yanıtı o basamağa yuvarlandığında tutuyorsa doğru sayılıyor. Bu kural yalnızca model yanıtlarının puanlanmasında geçerli, veri hazırlığını etkilemiyor.
