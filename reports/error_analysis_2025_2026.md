# 2025–2026 Yarış Bazlı Hata Analizi (Error Analysis)

Bu rapor, **2014–2023** verisiyle eğitilip **2024** ile Conformal kalibrasyonu yapılan modellerin hiç görmediği **47 test yarışındaki (2025 & 2026)** performansını koşul ve sürpriz yarış bazında inceler.

## 1. Yarış Koşullarına Göre Başarı Özeti

| Segment | Yarış Sayısı | Model Podyum P@3 | Grid Baseline P@3 | Model Galip İsabeti | Grid Galip İsabeti | %95 Conformal Podyum Recall |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| **Tüm Test (2025–2026)** | 47 | %69.5 | %67.4 | %61.7 | %66.0 | %82.3 |
| **2025 Sezonu** | 24 | %75.0 | %75.0 | %58.3 | %66.7 | %84.7 |
| **2026 Sezonu (Yeni Kurallar)** | 23 | %63.8 | %59.4 | %65.2 | %65.2 | %79.7 |
| **Kuru Yarışlar** | 39 | %68.4 | %67.5 | %61.5 | %64.1 | %82.0 |
| **Yağmurlu Yarışlar** | 8 | %75.0 | %66.7 | %62.5 | %75.0 | %83.3 |
| **Kalıcı Pistler** | 31 | %72.0 | %71.0 | %58.1 | %64.5 | %87.1 |
| **Sokak Pistleri** | 16 | %64.6 | %60.4 | %68.8 | %68.8 | %72.9 |

- **Kusursuz Tahmin (3/3 Podyum + Doğru Galip):** Toplam **9 / 47** yarışta model hem yarış galibini hem de podyumdaki 3 pilotun tamamını eksiksiz bildi.
- **En az 2/3 Podyum İsabeti:** Toplam **39 / 47 (%83.0)** yarışta podyumun en az 2 pilotu doğru tahmin edildi.

![Yarış Bazlı Hata Analizi](error_analysis_chart.png)

## 2. Modelin En Çok Zorlandığı 10 Sürpriz Yarış (Upsets)

Modelin yanıldığı yarışlar incelendiğinde ortak desen net biçimde görülür: **gerçek podyuma çıkan pilotların ortalama grid başlangıç sırası çok geridedir** (kazalar, güvenlik aracı zamanlaması, ani yağmur veya ön sıradaki araçların mekanik DNF'leri).

| Yarış | Hava | Tahmin Edilen İlk 3 | Gerçek İlk 3 | İsabet | Gerçek Podyum Ort. Grid | Gerçek Galip (Grid) | %95 Conformal Yakalanan |
| :--- | :-: | :--- | :--- | :-: | :-: | :--- | :-: |
| 2026 R20 Brazilian Grand Prix | Yağmurlu | ANT, NOR, RUS | NOR, VER, HAD | 1/3 | P9.0 | Lando Norris (P1) | 1/3 (3 aday) |
| 2026 R13 Italian Grand Prix | Kuru | RUS, LEC, HAM | ANT, RUS, VER | 1/3 | P8.7 | Andrea Kimi Antonelli (P19) | 2/3 (5 aday) |
| 2026 R21 Las Vegas Grand Prix | Kuru | VER, RUS, ANT | VER, NOR, PIA | 1/3 | P7.0 | Max Verstappen (P1) | 2/3 (4 aday) |
| 2026 R05 Canadian Grand Prix | Kuru | RUS, ANT, NOR | ANT, HAM, VER | 1/3 | P4.3 | Andrea Kimi Antonelli (P2) | 1/3 (4 aday) |
| 2026 R15 Azerbaijan Grand Prix | Kuru | RUS, LEC, PIA | RUS, VER, HAD | 1/3 | P4.3 | George Russell (P1) | 1/3 (4 aday) |
| 2026 R11 Hungarian Grand Prix | Kuru | LEC, NOR, HAM | NOR, VER, ANT | 1/3 | P4.0 | Lando Norris (P1) | 2/3 (6 aday) |
| 2026 R19 Mexico City Grand Prix | Kuru | HAM, RUS, LEC | VER, HAM, ANT | 1/3 | P3.3 | Max Verstappen (P5) | 3/3 (5 aday) |
| 2025 R17 Azerbaijan Grand Prix | Kuru | VER, NOR, PIA | VER, RUS, SAI | 1/3 | P2.7 | Max Verstappen (P1) | 1/3 (3 aday) |
| 2025 R12 British Grand Prix | Yağmurlu | PIA, NOR, VER | NOR, PIA, HUL | 2/3 | P8.0 | Lando Norris (P3) | 2/3 (5 aday) |
| 2025 R22 Las Vegas Grand Prix | Kuru | NOR, VER, RUS | VER, RUS, ANT | 2/3 | P7.7 | Max Verstappen (P2) | 2/3 (4 aday) |
