# Hibrit Motor Döneminde (2014–2026) Veri Sızıntısız Formula 1 Yarış Sonucu Tahmini: Gradyan Artırma, Tablo Temel Modelleri, Liste Bazlı Sinir Ağları, Meta-Sezgisel Öznitelik Seçimi ve Konformal Tahminleme

**Yazar:** Merve Bayrak  
**Kod ve Veri Deposu:** https://github.com/mervebyrk/formula-1  

---

## Öz

Formula 1 (F1) yarış sonuçlarının tahmin edilmesi; teknik kuralların sık değiştiği, güçlü sınıf dengesizliği içeren (20–22 pilottan yalnızca 1 galip ve 3 podyum) ve yarış-sonrası veri sızıntısına son derece açık olan zorlu bir zamansal sıralama problemidir. Literatürdeki pek çok çalışmada yarış sonrası oluşan değişkenlerin (yarış puanı, liderle bitiş farkı vb.) yanlışlıkla eğitim verisinde bırakılması veya rastgele veri bölünmesi, %99'un üzerinde yapay doğruluk skorlarına yol açarak öznitelik seçimi ve derin öğrenme değerlendirmelerini yanıltmaktadır. Bu çalışmada, **2014–2026 Hibrit Motor dönemini (13 sezon, 275 Grand Prix, 5.611 pilot-yarış satırı)** kapsayan, Jolpica F1 API ve Open-Meteo geçmiş hava durumu verileriyle kurulmuş **tamamen veri sızıntısız ve tekrarlanabilir** bir kıyaslama çerçevesi sunulmaktadır. Otomatik gelecek-bozma (*future-perturbation*) birim testleriyle doğrulanan **90 kesin yarış-öncesi öznitelik** üretilmiştir. **6 sezonluk kayan pencere zamansal çapraz doğrulaması (2021–2026; 2022 yer-etkisi ve 2026 aktif aerodinamik kural değişimlerini içeren 137 görülmemiş yarış)** kapsamında klasik modeller, gradyan artırma ağaçları (`CatBoost`, `LightGBM`, `XGBoost`), sıralama modelleri (`LGBMRanker`, `CatBoostRanker`), ön-eğitimli tablo temel modeli (`TabICL v2`), modern tablo derin öğrenmesi (`RealMLP`), gerçek 8-yarış sekansiyel PyTorch `TemporalGRU`/`TemporalAttnLSTM` ve Plackett-Luce kaybıyla eğitilen özgün `RaceSetTransformer` mimarisi kıyaslanmıştır. Çoklu aile topluluğu (`SOTA_Ensemble`), 6 sezon ortalamasında **0.9450 ± 0.0082 ROC-AUC** ile Grid Referansını (**0.9150 ± 0.0116**) istatistiksel olarak anlamlı biçimde geçmiştir (**Wilcoxon $p = 0.0013$**); 2025–2026 test setinde ise **0.9519 ROC-AUC** ve 2026'da **%68.12 Podyum P@3** (+8.70 puan) elde etmiştir. Tam grid sıralamasında `LGBMRanker` 137 yarışta istatistiksel olarak yüksek anlamlılık sağlamıştır (**Spearman 0.6697 vs. 0.6322, $p = 0.00044$**). Özel yarış galibi modeli (`CatBoost_Winner_Softmax`), 6 sezon ortalamasında **%60.46** (Pole Pozisyonu `%56.14`), 2026'da ise **%73.91 (17/23)** galip isabetine ulaşmıştır. Sızıntısız veride yapılan öznitelik seçimi kıyaslaması, önceki sızıntılı çalışmalardaki çöküş bulgusunu tersine çevirmiştir: `OriginalSHIO` ile 88 özniteliğin 34'e (%61) indirilmesi CatBoost ROC-AUC'sini (`0.9455 → 0.9486`), Karar Ağacı P@3'ünü (`+7.80` puan) ve Naive Bayes ROC-AUC'sini (`+1.37` puan; `SHAP Top-15` ile `+3.32` puan) artırmıştır. Son olarak, kayan Split Conformal Prediction %95 hedefinde 6 sezon ortalamasında **%95.73** ampirik kapsama sağlamış ve 2026 kural geçişindeki dağılım kaymasını nicel olarak ortaya koymuştur.

**Anahtar Kelimeler:** Formula 1, Yapay Zeka, Veri Sızıntısı, Tablo Temel Modelleri, Plackett-Luce Sıralama, Meta-Sezgisel Öznitelik Seçimi, Konformal Tahminleme.

---

## 1. Giriş

Formula 1, mühendislik inovasyonunun, pilot yeteneğinin, pist özelliklerinin ve hava koşullarının etkileşimiyle şekillenen en karmaşık motor sporları disiplinidir. 2014'te V6 turbo-hibrit motorlara geçiş, 2022'de yer-etkisi (*ground-effect*) aerodinamik kuralları ve 2026'da 11 takımlı sürdürülebilir yakıt/aktif aerodinamik dönemi veri dağılımını sürekli değiştirmektedir.

Önceki F1 makine öğrenmesi çalışmalarında ve 2024 tarihli önceki yüksek lisans tezimizin teknik denetiminde dört temel yöntemsel sorun belirlenmiştir: (1) yarış sonrası ortaya çıkan `points` ve `filled_splits` gibi sütunların girdi matrisinde kalmasıyla oluşan **veri sızıntısı**, (2) kapanan Ergast API ve kırılgan web kazıma süreçleri, (3) dengesiz veride yanıltıcı salt doğruluk (*accuracy*) kullanımı ile tek satırlık verinin LSTM'e zaman serisi gibi verilmesi, (4) kural değişimlerinde belirsizlik ölçümünün eksikliği. Bu çalışma söz konusu dört sorunu sistematik olarak çözerek 2014–2026 dönemini kapsayan kapsamlı bir bilimsel kıyaslama sunmaktadır.

---

## 2. Materyal ve Yöntem

### 2.1 Veri Seti ve Yarış-Öncesi Öznitelik Sözleşmesi
- **Veri Kaynakları:** 2014–2026 arası 13 sezon, **275 tamamlanmış Grand Prix**, **5.611 pilot-yarış satırı**. Yarış, sıralama (Q1–Q3) ve Sprint (2021+) verileri **Jolpica F1 API**'den; her pistin enlem-boylamı ve yarış başlangıç UTC saatine ait sıcaklık, nem, yağış, rüzgar ve bulutluluk verileri **Open-Meteo Arşiv API**'den çekilip `(season, round)` anahtarıyla birleştirilmiştir.
- **90 Kesin Yarış-Öncesi Öznitelik:** Pit-yolu başlangıcı düzeltilmiş `grid_position`, pist uzunluğundan bağımsız `qual_gap_to_pole_pct` ve `qual_gap_to_teammate_pct`, grid cezası farkı, Cumartesi Sprint puanları, yarış-öncesi şampiyona sıralaması, isim değiştiren takımların birleştirilmiş **takım soy ağacı** (Force India→Aston Martin, Sauber→Audi vb.) için aynı-yarış takım arkadaşı sızıntısını önleyecek şekilde yarış düzeyinde toplanıp `shift(1)` ile kaydırılmış 3/5/10 yarış formu, mekanik DNF güvenilirliği, dinamik çok-oyunculu **Elo reytingleri**, pilotun geçmiş ıslak zemin formu ve aynı yarış içindeki rakiplere göre göreceli z-skorları/sıralamaları.
- **Otomatik Sızıntı Testleri (`pytest`):** $t$ ve $t+1$ yarışlarının bitiş sonuçları bozulduğunda $t-1$ ve $t$ yarışlarının tüm 90 özniteliğinin bit düzeyinde aynı kaldığı kanıtlanmıştır.

### 2.2 Karşılaştırılan Yöntemler ve Değerlendirme Protokolü
- **Protokol A (Tekil Modern Test):** Eğitim `2014–2023` (204 yarış) → Doğrulama/Kalibrasyon `2024` (24 yarış) → Test `2025–2026` (47 yarış).
- **Protokol B (6 Sezonluk Kayan Pencere CV):** $S \in \{2021, 2022, 2023, 2024, 2025, 2026\}$ (**137 görülmemiş yarış**); her sezon yalnızca `2014..S-1` ile eğitilerek test edilmiş, `Grid_Baseline` ile eşleştirilmiş iki yönlü **Wilcoxon işaretli sıralar testi** uygulanmıştır.

---

## 3. Bulgular

### 3.1 6 Sezonluk Kayan Doğrulama Sonuçları (2021–2026, 137 Yarış)

| Model | ROC-AUC (Ort ± SS) | Wilcoxon $p$ (AUC) | PR-AUC Ort. | Podyum P@3 (Ort ± SS) | Galip Top-1 Ort. | Spearman (Ort ± SS) | Wilcoxon $p$ (Spr) | Brier Ort. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Grid_Baseline (Referans)* | *0.9150 ± 0.0116* | *—* | *0.6621* | *%66.34 ± 5.46* | *%56.14* | *0.6322 ± 0.0689* | *—* | *—* |
| LogReg_Raw | 0.9247 ± 0.0273 | 0.2898 | 0.6689 | %64.16 ± 6.18 | %47.50 | 0.6362 ± 0.0688 | 0.5335 | 0.0733 |
| RandomForest_Raw | 0.9410 ± 0.0073 | 0.0759 | 0.7122 | %66.88 ± 4.36 | %49.80 | 0.6399 ± 0.0553 | 0.8754 | 0.0666 |
| LightGBM | 0.9291 ± 0.0104 | 0.4812 | 0.6682 | %64.29 ± 5.24 | %42.38 | 0.6462 ± 0.0542 | 0.5021 | 0.0748 |
| **CatBoost_Recency** | **0.9406 ± 0.0076** | **0.0043\*\*** | 0.6927 | %66.20 ± 5.06 | %52.51 | **0.6642 ± 0.0493** | **0.0143\*** | 0.0671 |
| **LGBMRanker** | 0.9371 ± 0.0120 | 0.2723 | 0.6954 | %65.94 ± 5.54 | %50.23 | **0.6697 ± 0.0509** | **0.0004\*\*\*** | — |
| **TabICL_v2 (Sıfır Ayar)** | **0.9408 ± 0.0080** | **0.0197\*** | **0.7221** | %65.88 ± 6.36 | %56.92 | 0.6454 ± 0.0683 | 0.2949 | 0.0662 |
| RealMLP_PyTabKit | 0.9317 ± 0.0170 | 0.2111 | 0.6944 | %63.85 ± 7.68 | %49.38 | 0.5422 ± 0.0981 | <0.0001 | 0.0725 |
| **SOTA_Ensemble_3Fam** | **0.9450 ± 0.0082** | **0.0013\*\*** | **0.7201** | %65.70 ± 4.81 | %56.86 | 0.6088 ± 0.0599 | 0.0159 | **0.0655** |
| **CatBoost_Winner_Softmax** | **0.9631 ± 0.0253** *(Galip)* | — | 0.6212 | **%67.61 ± 4.13** | **%60.46** | 0.6095 ± 0.0503 | 0.0163 | **0.0276** |

### 3.2 Modern SOTA, Sekansiyel Derin Öğrenme ve Öznitelik Seçimi Bulguları
- **Protokol A (2025–2026 Test, 47 yarış):** 5 farklı aileyi birleştiren `SOTA_Ensemble_ValOpt` **0.9519 ROC-AUC**, **0.0603 Brier** ve 2026'da **%68.12 Podyum P@3** (+8.70 puan Grid üstü) elde etmiştir. `RealMLP` tekli model rekoruyla **%71.63 P@3**; pilotun son 8 geçmiş yarışını okuyan `TemporalGRU_Fusion` **0.9469 AUC** ve `TemporalAttnLSTM_Fusion` **%70.21 P@3** (2025'te **%76.39**); özgün `RaceSetTransformer` (Plackett-Luce) ise **0.9442 AUC** ve 2026'da **0.6907 Spearman** üretmiştir.
- **Öznitelik Seçimi Paradoksunun Çözümü:** Sızıntısız veride `OriginalSHIO` (88 → 34 öznitelik, %61 sıkıştırma) ile CatBoost ROC-AUC `0.9455 → 0.9486`'ya, Karar Ağacı P@3 `%57.45 → %65.25`'e (+7.80 puan), Naive Bayes ise `0.8917 → 0.9054`'e (`SHAP Top-15` ile **`0.9249`**) yükselmiştir.
- **Yağmurlu Yarışlar ve Konformal Garanti:** Yağmurlu 8 test yarışında model `%75.0` vs. `%66.7` (+8.3 puan) üstünlük kurmuştur. Kayan Split Conformal Prediction, %95 hedefinde 6 sezon ortalamasında **%95.73** kapsama sağlamış; yarış başına ortalama **4.28** aday pilotla gerçek podyumların **%82.6'sını** yakalamış, ancak 2026 kural geçişinde kapsamanın `%92.69`'a esnediğini nicel olarak göstermiştir.

---

## 4. Tartışma ve Sonuç

Bu çalışma, spor analitiğinde veri sızıntısı kontrolünün bilimsel sonuçları kökten değiştirebildiğini ampirik olarak kanıtlamaktadır. Sızıntısız veride görevle uyumlu kayıp fonksiyonları (podyum için çoklu-aile topluluk, galip için yarış-içi Softmax, tam grid için `LGBMRanker`), 6 tam sezon (137 yarış) boyunca başlangıç sırası kuralına karşı istatistiksel olarak anlamlı ($p = 0.00044 - 0.0013$) kazanımlar sağlamıştır. Çalışmanın tüm kodları, sızıntı testleri, hafif üretim modelleri ve canlı tahmin destekli Streamlit arayüzü açık erişimli olarak paylaşılmıştır.

---

## Kaynakça

[1] Bell, A., Smith, J., Sabel, C. E., & Jones, K. (2016). *Journal of Quantitative Analysis in Sports*, 12(2), 99–112.  
[2] Keertish Kumar, M., & Preethi, N. (2023). *Lecture Notes in Networks and Systems*, 540, 533–540.  
[3] Henderson, D. A., & Kirrane, L. J. (2018). *Bayesian Analysis*, 13(2), 335–358.  
[4] Hollmann, N., et al. (2025). TabPFN. *Nature*, 637, 319–326.  
[5] Qu, J., Holzmüller, D., Varoquaux, G., & Le Morvan, M. (2025). TabICL. *ICML 2025*.  
[6] Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). RealMLP / PyTabKit. *NeurIPS 2024*.  
[7] Angelopoulos, A. N., & Bates, S. (2023). Conformal Prediction. *Foundations and Trends in Machine Learning*, 16(4), 494–591.  
[8] Fakhouri, H. N., Hamad, F., & Alawamrah, A. (2022). Success History Intelligent Optimizer (SHIO). *The Journal of Supercomputing*, 78(5), 6461–6502.  
[9] Prokhorenkova, L., et al. (2018). CatBoost. *NeurIPS 2018*.  
[10] Chawla, N. V., et al. (2002). SMOTE. *JAIR*, 16, 321–357.
