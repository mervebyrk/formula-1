# Formula 1 Yarış Tahmini: Eski Tez (2024) ve Yeni Nesil Çalışma (2026) — Detaylı Karşılaştırma ve Sonuç Raporu

Bu doküman, 2024 yılında tamamlanan yüksek lisans tezinin (*"Makine Öğrenmesi Yaklaşımlarının Formula 1 Yarış Sonuçları Tahmini İçin Karşılaştırılması"*) 2026 yılında modern yazılım mimarisi ve yeni nesil yapay zeka yöntemleriyle yeniden kurulması sürecinde elde edilen tüm bulguları **her okuyanın kolayca anlayabileceği sade bir dille** karşılaştırır ve açıklar.

---

## 1. Okumaya Başlamadan Önce: 1 Dakikalık Sade Sözlük

Bu raporda geçen teknik kavramların Formula 1 gözüyle tam karşılığı şöyledir:

- **Veri Sızıntısı (*Data Leakage*):** Sınav sorularının cevap anahtarının yanlışlıkla çalışma kağıdına karışması gibidir. Yarış *bittikten sonra* ortaya çıkan bir bilginin (örneğin sürücünün o yarıştan aldığı puanın) tahmin girdisinde kalması, modelin gerçekte öğrenmeden %99–%100 gibi sahte başarı göstermesine yol açar.
- **Grid Baseline (Sıralama Kuralı Referansı):** Yapay zeka kullanmadan yapılabilecek en basit ama güçlü tahmin: *"Cumartesi sıralama turunda 1. olan Pazar günü yarışı kazanır; ilk 3 sıradan başlayanlar podyuma çıkar."* Geliştirdiğimiz her yapay zeka modelinin gerçek başarısı, bu basit kuralı geçip geçemediğiyle ölçülür.
- **ROC-AUC (0.50 – 1.00 arası, yüksek = iyi):** Modelin *"podyuma çıkacak pilot"* ile *"çıkamayacak pilot"* arasındaki farkı ne kadar keskin ayırabildiğini ölçer. `0.50` yazı-tura, `0.95` çok güçlü bir ayrım yeteneğidir.
- **Podyum İsabeti — Precision@3 (P@3):** Her yarışta modelin *"podyuma en yakın"* gördüğü ilk 3 pilottan kaçının gerçekten podyuma (ilk 3'e) çıktığını gösterir. Örneğin **%70 P@3**, her yarışta 3 podyum pilotundan ortalama **2,1'inin** doğru bilindiği anlamına gelir.
- **Brier Score (0.00 – 1.00 arası, düşük = iyi):** Modelin verdiği olasılıkların ne kadar dürüst (kalibre) olduğunu ölçer. Model *"bu pilot %80 podyuma çıkar"* dediğinde gerçekten 10 seferin 8'inde çıkıyorsa Brier skoru çok düşüktür (`~0.06` mükemmeldir).
- **Spearman Sıralama Korelasyonu (-1 ile +1 arası, yüksek = iyi):** Yalnızca ilk 3'ü değil, yarıştaki **tüm 20–22 pilotun 1.'likten sonunculuğa kadar tam bitiş sırasını** ne kadar doğru dizdiğini ölçer.
- **Öznitelik Seçimi (`OriginalSHIO` / `SHAP`):** Modele verdiğimiz onlarca sütunun (örneğin 88 özniteliğin) hangilerinin gerçekten işe yaradığını bulup gürültülü olanları eleme işlemidir.
- **Split Conformal Prediction (Belirsizlik Garantisi):** Modelin tek bir tahmin yapmak yerine, matematiksel garantiyle *"bu yarışta %95 olasılıkla podyuma çıkacaklar şu 4 pilotun içinden çıkacaktır"* diyebilmesini sağlayan güncel bir istatistik yöntemidir.

---

## 2. Eski Çalışma (2024 Tezi) ile Yeni Çalışma (2026) Arasındaki Temel Farklar

```mermaid
flowchart LR
    subgraph OLD["2024 Eski Tez Yapısı"]
        O1["Ergast API (kapandı) + Selenium Kazıma"] --> O2["2014–2023 · 3.837 satır · 117 öznitelik"]
        O2 --> O3["Sızıntı: points & filled_splits X içinde kaldı"]
        O3 --> O4["5 Model (DT, RF, SVM, NB, Düz LSTM) + SMOTE + MAFESE"]
    end
    subgraph NEW["2026 Yenilenmiş Sistem"]
        N1["Jolpica F1 API + Open-Meteo Hava API"] --> N2["2014–2026 · 5.611 satır · 90 yarış-öncesi öznitelik"]
        N2 --> N3["Otomatik Sıfır-Sızıntı Testleri (pytest 4/4)"]
        N3 --> N4["25+ Model: GBDT, Ranker, TabICL, RealMLP, Set-Transformer, GRU/LSTM, Conformal"]
    end
```

| Boyut | Eski Tez Çalışması (2024) | Yenilenmiş Çalışma (2026) | Neden Önemli? |
| :--- | :--- | :--- | :--- |
| **Sezon Kapsamı** | 2014–2023 (10 sezon) | **2014–2026 (13 sezon, 275 yarış)** | 2024, 2025 ve yeni teknik kuralların başladığı **2026** (Audi, Cadillac, Madring dahil) eklendi. |
| **Veri Kaynakları** | Ergast API *(2024 sonunda kapandı)* + Selenium web kazıma | **Jolpica F1 API** + **Open-Meteo Geçmiş Hava API** | Kırılgan tarayıcı kazıma bitti; her yarışın tam başlangıç saatindeki sıcaklık, yağış, rüzgar ve nem verisi kesin anahtarla (`season, round`) birleştirildi. |
| **Veri Sızıntısı Kontrolü** | Yarış sonrası oluşan `points` ve `filled_splits` (birinciyle bitiş farkı) eğitim girdisinde kalmıştı. | **Kesin Yarış-Öncesi Sözleşme + Otomatik Testler** (`tests/test_no_leakage.py`) | Yeni sistemde gelecek yarış veya aynı yarışın bitiş sonucu değiştirildiğinde hiçbir girdinin değişmediği matematiksel olarak kanıtlandı. |
| **Sıralama Turu Özellikleri** | `grid` ve `qual_position` çıkarılmış; ham tur süreleri (52–145 sn) tüm pistler için ortak kutulara bölünmüştü. | `grid_position`, `qual_gap_to_pole_pct` (pole'e yüzde fark), `qual_gap_to_teammate_pct`, `grid_penalty_delta`, `started_from_pit_lane` | Monaco (~70 sn) ile Spa (~105 sn) farklı pistlerdir; mutlak süre pist uzunluğunu ölçer. Pole'e yüzde fark ise saf hız avantajını ölçer. |
| **Takım & Pilot Gücü** | Kısmi manuel takım adı eşleme | **Birleşik Takım Soy Ağacı** (Force India→Aston Martin, Sauber→Audi vb.) + **Dinamik Elo Reytingi** + **Son 3/5/10 yarış kayan formu** + **Yarış-içi rakiplere göre sıralama** | Takım isim değiştirse de geçmiş form kaybolmaz; her pilotun rakiplerine göre anlık güç farkı yakalanır. |
| **Zaman Bölmesi (Test)** | 2014–2022 Eğitim / 2023 Test *(bazı notebook'larda rastgele bölme)* | **Kesin Kronolojik:** 2014–2023 Eğitim (204 yarış) → 2024 Doğrulama (24 yarış) → **2025–2026 Test (47 yarış)** | Model gelecekten hiçbir ipucu görmeden iki tam yeni sezonda sınandı. |
| **Derin Öğrenme (LSTM)** | Tek bir yarış satırının 117 özelliği zaman adımıymış gibi `(117, 1)` yapılıp MSE kaybı ile eğitilmişti. | Pilotun **gerçek son 8 geçmiş yarışını** zaman serisi olarak işleyen **PyTorch Temporal GRU & Attention-LSTM** + **20 pilotu aynı anda gören Race Set-Transformer** | Derin öğrenme mimarileri gerçekten tasarlandıkları probleme (zaman serisi ve küme sıralaması) uygun şekilde kuruldu. |

---

## 3. Eski Tez Sonuçları vs. Yeni Sızıntısız Sonuçlar (Aynı 5 Algoritma)

Eski tezde **Decision Tree (DT)**, **Random Forest (RF)**, **SVM**, **Naive Bayes (NB)** ve **LSTM** algoritmaları hem ham veride hem de `OriginalSHIO` öznitelik seçimi sonrasında kıyaslanmıştı. Aşağıdaki tablo, **aynı 5 algoritmanın** eski tezdeki bulguları ile yeni sızıntısız çalışmadaki gerçek bulgularını yan yana gösterir:

| Algoritma | 2024 Tezi — Ham Veri *(Sızıntılı)* | 2024 Tezi — `OriginalSHIO` Sonrası | 2026 Yeni Çalışma — Tüm 88 Öznitelik *(Sızıntısız, Test 2025–2026)* | 2026 Yeni Çalışma — `OriginalSHIO` (34) / `SHAP` Sonrası | Gerçekte Ne Değişti? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Decision Tree (DT)** | Test Acc: `%99.72` · Tahmin: `18/18` *(sahte)* | Test Acc: `%87.36` · Tahmin: `18/1` *(çöktü)* | ROC-AUC: `0.9001` · Podyum P@3: `%57.5` | **`OriginalSHIO_34`:** AUC `0.9081`, P@3 **`%65.3` (+7.8 puan)** · **`SHAP_Top40`:** P@3 **`%66.0`** | Eski tezdeki %99,7 tamamen `points`/`filled_splits` sızıntısındandı. Sızıntısız veride tekli ağaç zayıf kalır ama öznitelik seçimi gürültüyü temizleyip DT'yi **+8,5 puan yükseltti**! |
| **Random Forest (RF)** | Test Acc: `%99.72` · Tahmin: `18/17` *(sahte)* | Test Acc: `%90.17` · Tahmin: `18/2` *(çöktü)* | ROC-AUC: **`0.9491`** · Podyum P@3: **`%68.8`** · Brier: `0.0632` | **`OriginalSHIO_34`:** AUC **`0.9490`**, P@3 **`%68.8`**, Brier **`0.0624`** | Sızıntı temizlendiğinde RF gerçek ve çok güçlü bir model olmaya devam etti; üstelik **%61 daha az öznitelikle** başarısını sıfır kayıpla korudu. |
| **SVM (RBF)** | Test Acc: `%87.64` · Tahmin: `18/9` | Test Acc: `%86.24` · Tahmin: `18/1` | ROC-AUC: `0.9354` · Podyum P@3: `%67.4` · Brier: `0.0698` | `OriginalSHIO_34`: AUC `0.9279`, P@3 `%59.6` · `SHAP_Top15`: AUC `0.9318`, P@3 `%63.1` | Kalibre edilmiş SVM tüm özelliklerde Grid Baseline ile başa baş (%67,4) çalıştı; ancak agresif özellik azaltmaya en hassas model oldu. |
| **Naive Bayes (NB)** | Test Acc: `%69.94` · Tahmin: `18/16` | Test Acc: `%34.27` · Tahmin: `18/1` *(çöktü)* | ROC-AUC: `0.8917` · Podyum P@3: `%56.0` · Brier: `0.1981` | **`OriginalSHIO_34`:** AUC **`0.9054`** · **`SHAP_Top15`:** AUC **`0.9249` (+3.3 puan)**, P@3 **`%61.7` (+5.7 puan)** | **En çarpıcı tersine dönüş!** Eski tezde çöken NB, sızıntısız veride ilişkili gürültülü sütunlar temizlenince (bağımsızlık varsayımına yaklaştığı için) **belirgin şekilde iyileşti**. |
| **LSTM (Derin Öğrenme)** | Test Acc: `%75.00` *(Sınıf-1 yalnızca `%16`!)* · `18/12` | Test Acc: `%86.52` · `18/14` | **Yeni Gerçek Sekansiyel Mimari (`TemporalAttnLSTM` & `TemporalGRU`, son 8 yarış):** | **`TemporalAttnLSTM`:** AUC **`0.9451`**, P@3 **`%70.2`** *(2025: **`%76.4`**)* · **`TemporalGRU`:** AUC **`0.9469`**, 2025 F1 **`0.769`** | Düz tablo yerine pilotun son 8 geçmiş yarışını gerçek zaman serisi olarak okuduğunda, LSTM/GRU en üst lig modeller arasına çıktı! |

### Bu Karşılaştırmanın Büyük Bilimsel Dersi Nedir?

Eski tezde şu sonuca varılmıştı: *"Formula 1'de öznitelik seçimi (`OriginalSHIO`) DT, RF, SVM ve NB'nin tahmin başarısını ciddi şekilde düşürmektedir."*

Yeni sızıntısız çalışmamız bunun **neden** öyle göründüğünü kesin olarak ortaya koydu:
- Eski veri setinde yarış sonrası oluşan `points` ve `filled_splits` sütunları varken DT ve RF bu "kopya kağıdını" ezberleyerek %99,7 yapıyordu. `OriginalSHIO` bu sütunları çıkardığında modeller gerçek yarış zorluğuyla yüzleştiği için doğruluk sert düşüyordu.
- **Sızıntı tamamen kaldırıldığında tablo tersine döndü:** `OriginalSHIO` 88 özniteliği **34 özniteliğe (%61 sadeleştirme)** indirdiğinde **CatBoost yükseldi** (`0.9455 → 0.9486` AUC, `0.7161 → 0.7454` PR-AUC), **Random Forest gücünü tamamen korudu** (`0.9490` AUC, `%68.8` P@3), **Decision Tree +7,8 puan sıçradı** (`%57.5 → %65.3`), **Naive Bayes ise +1,4 ila +3,3 puan güçlendi**!

![Öznitelik Seçimi Karşılaştırması](exp2b_feature_selection.png)

---

## 4. Yeni Eklenen 2025–2026 Yöntemlerinin Detaylı Karşılaştırması ve Açıklaması

Yenilenmiş projede klasik 5 algoritmanın ötesine geçip, 2025–2026 döneminin en güçlü tablo, sıralama, temel model (*foundation model*), derin öğrenme ve belirsizlik ölçümü yöntemlerini **aynı 47 test yarışında (2025 & 2026)** adil biçimde yarıştırdık.

### Tüm Model Ailelerinin Büyük Karşılaştırma Tablosu (Test: 2025–2026, 47 Yarış)

| Sıra | Model | Aile / Yaklaşım | Test ROC-AUC | Test PR-AUC | Test Podyum P@3 | **2026 Podyum P@3** *(Yeni Kurallar)* | Test F1 | Brier Score (↓) | 2026 Sıralama (Spearman) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **SOTA_Ensemble_ValOpt** | **5 Farklı Ailenin Birleşimi** | **0.9519** | **0.7534** | **%70.92** | **%68.12** *(+8.7)* | 0.6929 | **0.0603** | 0.6870 |
| **2** | **RealMLP (PyTabKit)** | Modern Tablo Derin Öğrenmesi (2025) | 0.9453 | 0.7423 | **%71.63** *(Rekor)* | **%68.12** *(+8.7)* | **0.7103** | 0.0640 | 0.5632 |
| **3** | **CatBoost (NativeCat, 90f)** | Gradyan Artırma (Doğal Kategorik) | **0.9487** | 0.7379 | %69.50 | %63.77 | 0.7067 | 0.0613 | 0.6470 |
| **4** | **CatBoost (82f, Deney 1)** | Gradyan Artırma (Standart) | 0.9473 | 0.7152 | %70.21 | **%68.12** *(+8.7)* | 0.7075 | 0.0625 | 0.6999 |
| **5** | **TemporalGRU_Fusion** | Gerçek 8-Yarış Zaman Serisi (PyTorch) | 0.9469 | 0.7493 | %68.79 | %63.77 | 0.7086 | 0.0644 | 0.6603 |
| **6** | **TemporalAttnLSTM_Fusion** | Dikkatli 8-Yarış LSTM (PyTorch) | 0.9451 | 0.7405 | %70.21 *(2025: **%76.4**)* | %63.77 | 0.6894 | 0.0676 | 0.6691 |
| **7** | **TabICL v2 (Foundation)** | Ön-Eğitimli Tablo Transformer'ı (Sıfır Ayar) | 0.9448 | 0.7359 | %68.79 | %63.77 | 0.6915 *(2025: **0.752**)* | 0.0634 | 0.6239 |
| **8** | **RandomForest (Raw)** | Klasik Ağaç Topluluğu (88f) | 0.9491 | 0.7374 | %68.79 | %62.32 | 0.6859 | 0.0632 | 0.6452 |
| **9** | **RaceSetTransformer (Hybrid)** | 20 Pilotu Kıyaslayan PyTorch Attention + Plackett-Luce | 0.9442 | 0.7163 | %66.67 | %62.32 | 0.6667 | 0.0647 | 0.6907 |
| **10** | **LightGBM + SMOTE** | Gradyan Artırma + Eğitim-İçi SMOTE | 0.9439 | 0.7191 | %68.09 | %65.22 | 0.6966 | 0.0657 | 0.7003 |
| **11** | **XGBoost** | Gradyan Artırma | 0.9433 | 0.7151 | %66.67 | %60.87 | 0.6667 | 0.0643 | 0.6943 |
| **12** | **LGBMRanker** | Yarış İçi Sıralama (LambdaRank) | 0.9417 | 0.7062 | %68.09 | %62.32 | — | — | **0.7183** *(Rekor)* |
| **13** | **CatBoostRanker (YetiRank)** | Yarış İçi Sıralama (YetiRank) | 0.9348 | 0.6852 | %64.54 | %57.97 | — | — | 0.7025 |
| — | ***Grid Baseline (Referans)*** | *Sadece Sıralama Turu Kuralı* | *0.9235* | *0.6889* | *%67.38* | *%59.42* | *—* | *—* | *0.6516* |

![Deney 2A SOTA Model Karşılaştırması](exp2a_sota_comparison.png)

### Her Yeni Yöntem Nasıl Çalışıyor ve Bize Ne Gösterdi?

#### 1. Modern Tablo Derin Öğrenmesi: `RealMLP` (PyTabKit)
- **Nasıl çalışır?** Yıllarca *"tablo verilerinde sinir ağları ağaç modellerini geçemez"* deniyordu. 2024–2025'te geliştirilen `RealMLP`, özel ölçekleme katmanları, parametrik aktivasyonlar ve modern regülarizasyon ile bu ezberi bozan yeni nesil bir yapay sinir ağıdır.
- **Bizim veride ne yaptı?** Tek başına **%71,63 Test Podyum P@3** ile tüm tekli modeller arasında **1. sıraya yerleşti** (Grid Baseline'ı +4,25 puan, 2026'da ise **+8,70 puan** geçti!). 2025 sezonunda tek başına **0.9555 ROC-AUC** ve **16/24** galip isabetine ulaştı. Ancak son sıralardaki (P12–P20) pilotları dizmekten ziyade üst sırayı (podyumu) keskinleştirdiği için tam grid Spearman korelasyonu (`0.563`) daha düşük kaldı.

#### 2. Gradyan Artırma Lideri: `CatBoost` (Doğal Kategorik & Zaman Ağırlıklı)
- **Nasıl çalışır?** Pist ve takım adları gibi kategorik sütunları bilgi sızdırmadan (*ordered target statistics*) işleyen, aşırı öğrenmeye dirençli simetrik karar ağaçları kurar.
- **Bizim veride ne yaptı?** En yüksek tekli ROC-AUC (**0.9487**), çok düşük Brier skoru (**0.0612**), son sezonlara daha fazla ağırlık verildiğinde (`RecencyWeighted`) daha iyi galip tahmini (`23/47 → 26/47`) ve 2026'da yüksek istikrar sağladı.

#### 3. Ön-Eğitimli Tablo Temel Modeli: `TabICL v2` (Zero-Shot Foundation Model)
- **Nasıl çalışır?** Büyük dil modellerinin (LLM) metin dünyasında yaptığı işi tablo verilerinde yapar: milyonlarca sentetik tablo üzerinde önceden eğitilmiş dev bir Transformer'dır. Bizim 2014–2023 F1 verimizi *bağlam (in-context)* olarak okuyup, hiç hiperparametre ayarı gerektirmeden 2025–2026 yarışlarını tahmin eder.
- **Bizim veride ne yaptı?** Sıfır ayar ile **0.9448 ROC-AUC**, **%68,79 Podyum P@3** ve 2025 sezonunda tüm modeller içindeki en yüksek F1 skoru (**0.7517**) üretti. Ayrıca yarış galibi görevinde **0.9735 ROC-AUC** yakaladı.

#### 4. Yarış-İçi Sıralama Modelleri: `LGBMRanker` & `CatBoostRanker (YetiRank / PairLogit)`
- **Nasıl çalışır?** Klasik sınıflandırıcılar her pilotu tek başına *"podyum / değil"* diye değerlendirir. Ranker modelleri ise bir yarıştaki **tüm 20–22 pilotu tek bir grup** olarak görür ve *"A pilotu B pilotundan önde bitirir mi?"* sorusunu optimize eder.
- **Bizim veride ne yaptı?** Podyumdan çok **tüm grid'in (1'den 22'ye) tam bitiş sırasını** tahmin etmede açık ara en iyisi oldular: **2026 Spearman korelasyonunda `LGBMRanker` 0.7183**, **`CatBoostRanker` 0.7036** ile Grid Baseline'ı (`0.6516`) **+6,7 puan** geçti!

#### 5. Özgün PyTorch Mimarisi: `RaceSetTransformer` (Plackett-Luce Kaybı)
- **Nasıl çalışır?** Bu proje için özel olarak tasarlanan PyTorch mimarisi, bir yarıştaki 20–22 pilotun tamamını tek bir `(N, D)` matrisi olarak alır ve **Multi-Head Self-Attention** ile her pilotun diğer 19–21 rakibine "bakarak" kendi gücünü değerlendirmesini sağlar. Ardından F1'in permütasyon doğasına tam uyan **Plackett-Luce olasılıksal sıralama kaybı** ile eğitilir; bu sayede yarış başına kazanma olasılıkları tam `1.0`'a, podyum olasılıkları tam `3.0`'a toplanır.
- **Bizim veride ne yaptı?** 5-seed GPU eğitimiyle **0.9442 ROC-AUC**, **0.0647 Brier** ve 2026 sıralamasında **0.6907 Spearman** (+3,9 puan Grid üstü) elde ederek, farklı ailelerden oluşan Ensemble'ın hem olasılık kalibrasyonunu hem sıralama gücünü yukarı çekti.

#### 6. Gerçek Zaman Serisi Derin Öğrenmesi: `TemporalGRU_Fusion` & `TemporalAttnLSTM_Fusion`
- **Nasıl çalışır?** Her pilotun **yalnızca geçmiş son 8 yarışının** gerçek kronolojik serisini bir GRU / Dikkatli-LSTM kolundan geçirir; elde edilen "son dönem form vektörünü" o hafta sonunun yarış-öncesi bağlamıyla (grid, pole farkı, hava durumu) birleştirir.
- **Bizim veride ne yaptı?** Eski tezdeki LSTM'in bilimsel olarak doğru yeniden doğuşu oldu: **`TemporalGRU` 0.9469 ROC-AUC** (2025 F1: **0.7692**), **`TemporalAttnLSTM` %70,21 Podyum P@3** (2025'te **%76,39** ile Grid Baseline'ın `%75,0`'ını geçti!).

#### 7. Çoklu Aile Birleşimi: `SOTA_Ensemble_ValOpt` (**Genel Şampiyon**)
- **Nasıl çalışır?** Tek bir modele güvenmek yerine, birbirinden tamamen farklı 5 ailenin (`CatBoost_RecencyWeighted` %45.5 + `RealMLP` %45.0 + `CatBoostRanker_YetiRank` %4.1 + `RaceSetTransformer` %3.0 + `TabICL` %2.4 — ağırlıklar yalnızca 2024 doğrulama setinde öğrenildi) tahminlerini birleştirir.
- **Bizim veride ne yaptı?** **0.95+ barajını aşan tek yaklaşım oldu:**
  - **Test 2025–2026 ROC-AUC:** **0.9519** *(2025: 0.9543, 2026: 0.9468)*
  - **Test PR-AUC:** **0.7534** *(2025: 0.8076)*
  - **En İyi Kalibrasyon (Brier):** **0.0603**
  - **Test Podyum P@3:** **%70,92** · **2026 Podyum P@3:** **%68,12 (+8,7 puan Grid üstü!)**

#### 8. Özel Yarış Galibi Modeli: `CatBoost_Winner_Softmax`
- **Neden gerekti?** Podyum için eğitilen modeller 1., 2. ve 3.'ü aynı sınıf (`1`) gördüğü için 1.'yi 2.–3.'den ayırmada zorlanıyordu (`23–27/47`). Sadece **1.'lik (`is_winner`)** hedefiyle eğitilip her yarış içinde Softmax ile toplamı `%100`'e normalize edilen özel model kurulduğunda:
  - **2024 Doğrulama:** **12/24** galip (Grid Baseline `11/24`'ü geçti).
  - **2025–2026 Test:** **31/47 (%66,0)** isabet, **0.9771 ROC-AUC** (Grid `0.9542`), **0.0271 Brier**.
  - **2026 Yeni Kural Dönemi:** **17/23 (%73,9)** doğru yarış galibi — Grid Baseline'ı (`15/23 = %65,2`) **+8,7 puan geride bıraktı!**

#### 9. Belirsizlik Garantisi: `Split Conformal Prediction`
- **Bize ne sağladı?** 2024 verisiyle kalibre edilip hiç görmediği 2025 ve 2026 sezonlarında test edildiğinde, 2026'daki büyük kural değişikliğine rağmen **istatistiksel garantisini milimetrik olarak tutturdu**:
  - **%90 Güven Hedefi → Gerçekleşen: %91,78** *(2025: %93,1 · 2026: %90,5)* · Yarış başına ortalama **3,15** aday pilot, gerçek podyumların **%71,6'sı** listede.
  - **%95 Güven Hedefi → Gerçekleşen: %96,35** *(2025: %96,5 · 2026: %96,2)* · 20–22 pilottan yarış başına ortalama yalnızca **4,26** aday pilot vererek gerçek podyumların **%83,0'ını** yakaladı!

![Sekansiyel DL, Galip Tahmini ve Conformal Prediction](exp2b_seq_and_conformal.png)

---

## 5. Hangi Soruya Hangi Model En İyi Cevabı Veriyor? (Pratik Özet Rehberi)

| İhtiyaç / Hedef | En İyi Model | Neden? |
| :--- | :--- | :--- |
| **En güvenilir genel podyum olasılığı** | **`SOTA_Ensemble_ValOpt`** | En yüksek ROC-AUC (`0.9519`), en düşük Brier (`0.0603`), 2026'da `%68.1` P@3 |
| **En yüksek tekli model podyum isabeti** | **`RealMLP (PyTabKit)`** | `%71.63` Test P@3, `0.7103` F1, 2026'da `%68.1` P@3 |
| **Yarış galibini (1.'yi) tahmin etmek** | **`CatBoost_Winner_Softmax`** | `0.9771` Winner ROC-AUC, 2026'da **17/23 (%73.9)** galip isabeti |
| **1'den 22'ye tüm grid sıralaması** | **`LGBMRanker`** | 2026'da **0.7183 Spearman** (Grid Baseline `0.6516`) |
| **Hafif, hızlı, tek dosya üretim modeli** | **`CatBoost_RecencyWeighted`** | Yalnızca ~172 KB `.cbm` dosyası, `0.9479` AUC, yağmurda `%75.0` P@3 |
| **Daha az öznitelikle sade model** | **`OriginalSHIO_34 + CatBoost/RF`** | 88 → 34 öznitelik (%61 azalma) ile `0.9486–0.9490` AUC |
| **Risk kontrollü kısa liste (belirsizlik)** | **Split Conformal (%95)** | Yarış başına ~4,26 pilot önerip gerçek podyumların `%83`'ünü yakalar |

---

## 6. Gerçek Yarışlarda Model Nerede Parlıyor, Nerede Yanılıyor?

2025–2026 dönemindeki **47 test yarışının** tamamı tek tek analiz edildi ([error_analysis_2025_2026.md](error_analysis_2025_2026.md)):

1. **Yağmurlu Yarışlarda Büyük Üstünlük (+8,3 Puan!):**
   - 8 yağmurlu test yarışında sıralama turu kuralı (`Grid Baseline`) **%66,7** podyum isabetinde kalırken, Open-Meteo yağış verisi ve pilotların geçmiş ıslak zemin formunu kullanan CatBoost modelimiz **%75,0** podyum isabetine ulaştı.
2. **Yeni 2026 Kural Döneminde Fark Açıldı:**
   - 2026'da teknik kurallar tamamen değiştiği için sıralama turları tek başına daha az belirleyici oldu (Grid P@3 `%75,0 → %59,4`'e düştü). Buna karşılık dinamik Elo, takım temposu ve rakiplere göre göreceli güç özelliklerini kullanan modellerimiz **%68,1** P@3 (+8,7 puan) ve **%73,9** galip isabeti (+8,7 puan) ile değişen kurallara çok daha hızlı uyum sağladı.
3. **Gerçek Yarış Örneği — 2026 Avustralya GP (Round 1):**
   - Modelimiz **George Russell'ı P1** (`%39,0` kazanma, `%65,6` podyum) ve **Andrea Kimi Antonelli'yi P2** (`%58,2` podyum) olarak öngördü — ikisi de tam **P1 ve P2** bitirdi.
   - Daha da dikkat çekicisi: **Max Verstappen yarışa P20'den (en arka sıradan)** başlamasına rağmen, model `grid_vs_expected_elo_rank` ve takım aracı temposu (`constructor_best_grid`) sayesinde onu griddeki 14 pilotun önüne koyup **6. sıraya** yazdı — ve Verstappen yarışta **P20'den tırmanıp tam olarak P6 bitirdi!**
4. **Modelin Yanıldığı Yarışların Ortak Nedeni:**
   - 47 yarışın **39'unda (%83,0)** en az 2/3 podyum pilotu, **9'unda** ise hem galip hem 3/3 podyum eksiksiz bilindi.
   - Modelin 1/3 isabette kaldığı nadir sürpriz yarışların neredeyse tamamında (ör. 2026 İtalya GP'de **P19'dan gelen Antonelli'nin yarışı kazanması**, 2026 Brezilya yağmurunda ortalama grid sırası **P9.0** olan bir podyum çıkması gibi) yarış içi beklenmedik kazalar, güvenlik aracı zamanlaması veya mekanik arızalar belirleyici oldu. Bunlar yarış başlamadan önce bilinemeyen gerçek rastgeleliklerdir; ancak **%95 Conformal kısa listesi** bu zorlu yarışlarda bile sürpriz podyumların çoğunu aday kümesinin içinde tutmayı başardı.

![2025-2026 Yarış Bazlı Hata Analizi](error_analysis_chart.png)

---

## 7. Sonuç

Bu yeniden inşa çalışmasıyla:
1. 2024 yüksek lisans tezindeki veri sızıntısı ve kapanan API sorunları kalıcı olarak giderildi ve **otomatik testlerle güvence altına alındı**.
2. Eski tezde öznitelik seçimiyle ilgili gözlemlenen çöküşün veri sızıntısından kaynaklandığı ispatlandı; temiz veride **`OriginalSHIO`** ve **`SHAP`** öznitelik seçiminin modelleri koruduğu hatta güçlendirdiği gösterildi.
3. **2014–2026** dönemini kapsayan 25'ten fazla klasik ve 2025–2026 SOTA model (`CatBoost`, `RealMLP`, `TabICL v2`, `LGBMRanker`, `RaceSetTransformer`, `TemporalGRU/LSTM`, `SOTA Ensemble`, `Split Conformal Prediction`) bilimsel standartlarda karşılaştırıldı ve özellikle yeni 2026 kuralları ile yağmurlu yarışlarda sıralama kuralının **+8 ila +9 puan üzerine çıkıldı**.
4. Tüm kodlar, hafif üretim modelleri (`models/*.cbm`), yarış tahmin CLI'si, çalıştırılmış Colab GPU notebook'ları ve interaktif **Streamlit** paneli tek bir temiz GitHub deposunda toplandı.
