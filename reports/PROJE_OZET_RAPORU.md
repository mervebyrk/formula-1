# Formula 1 Yarış Sonucu Tahmin Projesi (2014–2026) — Özet Sonuç ve Durum Raporu

**Tarih:** Aralık 2026  
**Kapsam:** 2014–2026 Hibrit Motor Dönemi (13 sezon, 275 Grand Prix, 5.611 pilot-yarış satırı)  
**Hedef Depo:** `https://github.com/mervebyrk/formula-1`

---

## 1. Bu Projede Ne Yaptık? (Eski Tezden Farkı)

Bu çalışma, 2024 yılında tamamlanan yüksek lisans tezinin (*"Makine Öğrenmesi Yaklaşımlarının Formula 1 Yarış Sonuçları Tahmini İçin Karşılaştırılması"*) sıfırdan, modern yazılım mimarisiyle ve güncel 2025–2026 yapay zeka yöntemleriyle yeniden inşasıdır.

Eski çalışmaya göre yapılan **4 temel iyileştirme**:
1. **Veri Sızıntısı Tamamen Giderildi:** Eski tez kodlarında yarış *bittikten sonra* oluşan puan (`points`) ve liderle zaman farkı (`filled_splits`) sütunları yanlışlıkla eğitim verisinde kalmıştı; bu da Karar Ağacı ve Random Forest'ın sahte biçimde %99,7–%100 doğruluk göstermesine neden oluyordu. Yeni sistemde **yalnızca yarış başlamadan önce bilinen 90 öznitelik** kullanıldı ve bu durum otomatik testlerle (`tests/test_no_leakage.py`) matematiksel olarak kanıtlandı.
2. **Güncel ve Güvenilir Veri Kaynakları:** Kapanan Ergast API ve kırılgan web kazıma (Selenium) yerine resmi devam niteliğindeki **Jolpica F1 API** ve tüm 2014–2026 yarış günleri için **Open-Meteo Geçmiş Hava Durumu API** kullanıldı. 2024, 2025 ve yeni teknik kuralların başladığı **2026** sezonları (Audi, Cadillac ve Madring dahil) eklendi.
3. **Akıllı F1 Öznitelikleri:** Pilot ve takımlar için dinamik **Elo güç puanları**, isim değiştiren takımların birleştirilmiş geçmişi (örn. Force India → Racing Point → Aston Martin; Sauber → Alfa Romeo → Audi), her pistte pole pozisyonuna yüzde fark, takım arkadaşına göre fark, son 3/5/10 yarış formu, mekanik arıza oranları ve aynı yarış içindeki rakiplere göre göreceli sıralamalar üretildi.
4. **Hafif Yerel + Colab Pro GPU İş Akışı:** Bilgisayarda ağır kütüphane veya GB'lık veri tutulmadan (tüm proje + veriler ~4,8 MB), ağır eğitimler doğrudan **Colab Pro Tesla T4 GPU** üzerinde çalıştırıldı (3 büyük deney toplam yalnızca **0,65 compute unit** harcadı).

---

## 2. Deney Tasarımı (Adil Test Kuralı)

Gelecekten bilgi sızmaması için veriler rastgele değil, **kesin zaman sırasıyla** bölündü:
- **Eğitim (Öğrenme):** 2014–2023 (204 yarış, 4.147 satır)
- **Doğrulama (Ayarlama & Kalibrasyon):** 2024 (24 yarış, 479 satır)
- **Nihai Test (Modelin Hiç Görmediği Gelecek Yarışlar):** 2025 (24 yarış) + 2026 (23 yarış) = **47 yarış (985 satır)**

Tüm modeller, en basit ama çok güçlü bir kural olan **Grid Baseline** (*"Sıralama turunda 1. olan yarışı kazanır, ilk 3 podyuma çıkar"*) ile kıyaslandı.

---

## 3. Şu Ana Kadar Çıkan Sonuçlar (Basit ve Net Özet)

### A. Podyum (İlk 3) Tahmini — Modeller Sıralama Kuralını Geçti mi?

**Evet — özellikle kural değişikliğinin yaşandığı zorlu 2026 sezonunda çok belirgin bir farkla!**

| Model | Ne Tür Bir Yöntem? | Genel Başarı (Test ROC-AUC) | 2025–2026 Podyum İsabeti (P@3) | 2026 Podyum İsabeti (P@3) | Olasılık Kalitesi (Brier ↓) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Grid Baseline* | *Sadece sıralama turu kuralı (Referans)* | *0.9235* | *%67.4* | *%59.4* | *—* |
| **SOTA Ensemble (ValOpt)** | **5 farklı model ailesinin birleşimi** | **0.9519** | **%70.9** | **%68.1 (+8.7 puan)** | **0.0603** |
| **RealMLP (PyTabKit)** | Modern tablo derin öğrenmesi (2025 SOTA) | 0.9453 | **%71.6 (+4.2 puan)** | **%68.1 (+8.7 puan)** | 0.0640 |
| **CatBoost (NativeCat)** | Modern gradyan artırma (ağaç topluluğu) | 0.9487 | %69.5 | %63.8 | 0.0613 |
| **TemporalAttnLSTM** | Son 8 yarışı okuyan gerçek zaman serisi LSTM | 0.9451 | %70.2 *(2025: **%76.4**)* | %63.8 | 0.0676 |
| **TemporalGRU** | Son 8 yarışı okuyan gerçek zaman serisi GRU | 0.9469 | %68.8 *(2025 F1: **0.769**)* | %63.8 | 0.0644 |
| **TabICL v2** | Ön-eğitimli tablo temel modeli (sıfır ayar) | 0.9448 | %68.8 | %63.8 | 0.0634 |
| **RaceSetTransformer** | 20 pilotu aynı anda kıyaslayan PyTorch Attention | 0.9442 | %66.7 | %62.3 | 0.0647 |
| **LGBMRanker** | Yarış içi tam sıralama modeli | 0.9417 | %68.1 | %62.3 *(Sıralama: **0.718**)* | — |

**Bu tablo sade dille ne anlatıyor?**
- **En iyi tekli podyum tahmincisi `RealMLP`:** 47 test yarışında her yarışın podyumundaki 3 pilottan ortalama **2,15'ini (%71,6)** doğru bildi; 2026'da sıralama kuralını **+8,7 puan** geride bıraktı.
- **En dengeli ve güvenilir sistem `SOTA Ensemble`:** Ağaç modelleri (`CatBoost`), modern derin öğrenme (`RealMLP`), sıralama modeli (`YetiRank`), temel model (`TabICL`) ve yarış-içi dikkat ağını (`RaceSetTransformer`) birleştirerek **0.9519 ROC-AUC** ve en iyi olasılık kalibrasyonunu (**0.0603 Brier**) yakaladı.
- **Eski tezdeki LSTM doğru kurulduğunda çok güçlü çıktı:** Pilotun son 8 geçmiş yarışını gerçek bir zaman serisi olarak işleyen `TemporalAttnLSTM` ve `TemporalGRU`, 2025 sezonunda podyumda **%76,4** isabete ve **0.769 F1** skoruna ulaştı.

![Deney 2A SOTA Model Karşılaştırması](exp2a_sota_comparison.png)

---

### B. Yarış Galibi (1.'lik) Tahmini — Özel Model Ne Kazandırdı?

İlk deneylerde modeller "İlk 3'e girer mi?" diye eğitildiği için 1. sırayı 2. ve 3. sıradan ayırmakta zorlanıyordu. Deney 2B'de yalnızca **yarış galibine (`is_winner`)** odaklanan ve her yarışta 20 pilotun kazanma olasılıklarının toplamını tam `%100` yapan **Softmax kalibreli** modeller eğittik:
- **`CatBoost_Winner_Softmax`**:
  - **2024 Doğrulama:** **12/24** doğru galip (Grid Baseline `11/24`'ü geçti).
  - **2025–2026 Toplam:** **31/47 (%66,0)** isabet, **0.9771 ROC-AUC** (Grid Baseline `0.9542`) ve çok keskin olasılık kalibrasyonu (**0.0271 Brier**).
  - **2026 Yeni Kural Dönemi:** **23 yarışın 17'sinde (%73,9)** galibi doğru tahmin ederek Grid Baseline'ı (`15/23 = %65,2`) **+8,7 puan geçti**!

---

### C. Eski Tezin Ana Sorusu: Öznitelik Seçimi (`OriginalSHIO` / `SHAP`) Gerçekte İşe Yarıyor mu?

Eski tezde veri sızıntısı bulunduğu için, `OriginalSHIO` sızıntılı sütunları çıkardığında tüm modeller çökmüş ve *"öznitelik seçimi F1'de zararlıdır"* gibi yanıltıcı bir sonuç görünmüştü.

Sızıntısız veride **88 sayısal özniteliği** `OriginalSHIO` (**34 öznitelik — %61 sadeleştirme**) ve `SHAP` (Top-40 / 25 / 15) ile karşılaştırdığımızda **gerçek bilimsel sonuç ortaya çıktı:**
- **CatBoost:** 88 öznitelikle `0.9455` olan ROC-AUC, `OriginalSHIO` ile yalnızca **34 öznitelik** kullanarak **`0.9486`'ya yükseldi** (PR-AUC `0.7161 → 0.7454`).
- **Random Forest:** 34 öznitelikle (`0.9490` AUC, `%68.8` P@3) başarısını hiç kaybetmedi.
- **Karar Ağacı (DT):** Gereksiz gürültü atılınca podyum başarısı `%57.5`'ten **`%65.3`'e (+7,8 puan)**, `SHAP Top-40` ile **`%66.0`'a** fırladı.
- **Naive Bayes:** Eski tezde %34'e çöken NB, sızıntısız veride öznitelik seçimiyle **ciddi şekilde iyileşti** (`0.8917 → 0.9054` OriginalSHIO, **`0.9249` SHAP Top-15**).

**Özet:** Sızıntı temizlendiğinde meta-sezgisel (`OriginalSHIO`) ve `SHAP` tabanlı öznitelik seçimi, F1 verisinde modelleri bozmuyor; aksine **%60'a varan daha az öznitelikle eşit veya daha yüksek başarı** sağlıyor.

![Öznitelik Seçimi Kıyaslaması](exp2b_feature_selection.png)

---

### D. Belirsizlik Garantisi: Split Conformal Prediction

Klasik modeller sadece *"X pilotu %62 podyuma çıkar"* der; ne kadar emin olduğunu garanti etmez. 2024 verisiyle kalibre ettiğimiz **Split Conformal Prediction** yöntemini 2025 ve 2026'da test ettik:
- **%90 Güven Hedefi:** Gerçekte **%91,78** kapsama sağladı (2025: `%93,1`, 2026: `%90,5`). Yarış başına yalnızca **3,15 pilotu** podyum adayı olarak işaretleyip gerçek podyumların **%71,6'sını** yakaladı.
- **%95 Güven Hedefi:** Gerçekte **%96,35** kapsama sağladı (2025: `%96,5`, 2026: `%96,2`). 20–22 pilottan ortalama yalnızca **4,26 pilotluk** dar bir kısa liste çıkararak gerçek podyumların **%83,0'ını** içine aldı.

![Sekansiyel DL, Galip Tahmini ve Conformal Prediction](exp2b_seq_and_conformal.png)

---

## 4. Eksik Kalan Kısımlar ve Önerilen Sonraki Adımlar

Projede temel araştırma, veri hattı, sızıntı testleri ve 3 büyük deney paketi (Deney 1, 2A, 2B) **tamamlandı**. Şu an eksik veya isteğe bağlı olarak eklenebilecek kısımlar öncelik sırasıyla şunlardır:

| Öncelik | Eksik / Kalan Kısım | Mevcut Durum | Yapılırsa Ne Kazandırır? |
| :-: | :--- | :--- | :--- |
| **1 (Hemen)** | **GitHub'a Push İşlemi** | Tüm commit'ler yerelde `main` dalında hazır; henüz uzak repoya gönderilmedi. | Kodlar, grafikler, rapor ve Colab notebook'ları `github.com/mervebyrk/formula-1` üzerinde yayına girer. |
| **2 (Yüksek)** | **Model Kaydetme & Canlı Yarış Tahmin Aracı (`predict_race.py`)** | Modeller kıyaslandı ancak eğitilmiş ağırlıklar kaydedilip yeni yarış tahmin eden bir CLI/fonksiyon yazılmadı. | Herhangi bir GP'nin sıralama turları bittikten hemen sonra tek komutla **podyum, galip ve Conformal kısa liste** tahmini alınabilir. |
| **3 (Yüksek)** | **Yarış Bazlı Hata Analizi (Error Analysis)** | Genel metrikler çıkarıldı; modelin özellikle yanıldığı sürpriz yarışlar (yağmur, güvenlik aracı, DNF) tek tek listelenmedi. | Modelin zayıf noktalarını ve gerçek F1 dinamiklerini derinlemesine gösterir (hem makale hem mülakatlar için çok değerli). |
| **4 (Orta)** | **İnteraktif Streamlit Web Paneli** | Henüz arayüz yok; çıktılar JSON ve PNG olarak `reports/` içinde. | Tarayıcıda yarış seçip gerçek sonuç vs. model tahmini, SHAP açıklaması ve Conformal olasılıklarını gösteren canlı portföy uygulaması olur. |
| **5 (Orta)** | **FastF1 Antrenman & Lastik Verileri (FP1–FP3)** | Şu an Jolpica (sıralama/grid/sprint/sonuç) + Open-Meteo hava durumu kullanılıyor. | Colab'da 2018+ için serbest antrenman uzun sürüş temposu (*long-run pace*), pist sıcaklığı ve lastik hamuru eklenerek özellikle yarış temposu tahmini güçlendirilebilir. |
| **6 (Opsiyonel)** | **Optuna Hiperparametre Ayarı & Çoklu Sezon Kayan CV** | Tek bir zamansal bölme (`<=2023 / 2024 / 2025-2026`) ve dengeli sabit parametrelerle çalışıldı. | 2021–2026 arası her sezon için kayan pencere (expanding-window) ortalama ± standart sapma verilerek akademik istatistiksel sağlamlık artırılır. |
| **7 (Opsiyonel)** | **Akademik Makale Güncellemesi** | Eski tez makalesi 2024 tarihli sızıntılı verilere dayanıyor. | Bu yeni sızıntısız 2014–2026 sonuçlarıyla çok daha güçlü yeni bir konferans/dergi makalesi hazırlanabilir. |

---

## 5. Proje Dosya Haritası

- **Veri Setleri:** `data/processed/f1_dataset_2014_2026.parquet` (654 KB) & `.csv` (3,6 MB)
- **Otomatik Sızıntı & Bütünlük Testleri:** `tests/test_no_leakage.py` (`3/3 geçti`)
- **Deney Scriptleri:** `scripts/run_colab_benchmark.py`, `scripts/run_colab_exp2a_sota.py`, `scripts/run_colab_exp2b_seq_fs_conformal.py`
- **Çalıştırılmış Colab Notebook'ları:** `notebooks/01_colab_baseline_and_ml.ipynb`, `notebooks/02a_sota_gpu_executed.ipynb`, `notebooks/02b_seq_fs_conformal_executed.ipynb`
- **Sayısal Çıktılar & Grafikler:** `reports/data_audit.json`, `reports/colab_benchmark_results.json`, `reports/colab_exp2a_sota_results.json`, `reports/colab_exp2b_results.json`, `reports/*.png`
