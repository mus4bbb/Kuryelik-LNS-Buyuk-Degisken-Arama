# Gezgin Satıcı Probleminin (kroA100) Büyük Komşuluk Arama (LNS) ile Çözümü

## Grup Bilgileri
* **Grup Adı:** Kuryelik İsimler
* **Grup Üyeleri:** Arda Orçun Tekin — 251108022; Hüseyin Efe Teke — 251108009; Musab Yüksel — 251108027 (https://github.com/Efe-20/Kuryelik-LNS-Buyuk-Degisken-Arama
https://github.com/mus4bbb/Kuryelik-LNS-Buyuk-Degisken-Arama https://github.com/ardaorcuntekin/Kuryelik-LNS-Buyuk-Degisken-Arama)

## Algoritma Özeti
TSPLIB `kroA100` (100 şehir, optimum 21282) için **Büyük Komşuluk Arama (LNS)**: her iterasyonda turdan k = oran × n şehir sökülür, en ucuz ekleme (greedy cheapest insertion) ile geri kurulur; yeni tur mevcut turdan kötü değilse kabul edilir.

* **Sökme yöntemleri:** `rastgele` (k şehir rastgele) ve `yakınlık` (rastgele tohum şehir + en yakın 2k şehirlik havuzdan rastgele k-1 şehir).
* **Sökme oranları:** %10, %20, %30.
* **Başlangıç turu:** rastgele başlangıç şehrinden en yakın komşu.
* **Ayar:** (yöntem × oran) berlin52 üzerinde denenir, en düşük ortalama sapmalı ayar ana ayar seçilir; sonuçlar kroA100'de verilir.
* **Karşılaştırma:** rastgele tur, en yakın komşu, NN + 2-opt, derste yazılan GA; 10 tohum (1–10), LNS ve GA için 3.0 sn/koşu.

## Dosya Yapısı
```text
data/        berlin52 ve kroA100 (.tsp ve .opt.tour)
sonuclar/    berlin52_ayar.csv, sonuc_tablosu.csv, ham_sonuclar.csv
lns.py       LNS çekirdeği (sökme, kurma, ana döngü)
ga_hoca.py   derste yazılan GA (süre bütçesi eklenmiş)
tsp_common.py  veri okuma, mesafe, NN, 2-opt
deneyler.py  doğrulama + berlin52 ayarı + kroA100 karşılaştırma tablosu
```

## Çalıştırma
```bash
pip install -r requirements.txt
python deneyler.py            # tam deney (~5 dk)
python deneyler.py --hizli    # kısa deneme
```

## Durum
Üretilenler: `berlin52_ayar.csv`, `sonuc_tablosu.csv`, `ham_sonuclar.csv` ve dört zorunlu grafik (`grafik1`–`grafik4`, 200 dpi). Sıradaki adım: rapor.
Not: süreler makineye bağlıdır; GA'nın 3 sn'de ulaştığı sonuç bilgisayarın hızına göre değişir.
