# LinkedIn Paylaşım Paketi (Türkçe & İngilizce + Görsel Galeri Rehberi)

**Canlı Uygulama (Streamlit):** https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/  
**GitHub Deposu:** https://github.com/mervebyrk/formula-1  

---

## Paylaşıma Eklenecek Görsel Paketi (Önerilen Sıra)

LinkedIn'de **çoklu görsel galerisi (4 görsel)** veya **PDF Carousel** olarak aşağıdaki sırayla eklemeniz en yüksek okunma ve etkileşimi sağlar:

| Sıra | Görsel Dosyası | Ne Gösteriyor? | Önerilen Alt Yazı (Caption) |
| :-: | :--- | :--- | :--- |
| **1 (Kapak)** | `reports/linkedin_hero_cover.jpg` | F1 + Yapay Zeka kapak görseli (akışta dikkat çekici görsel) | *2014–2026 Hibrit Dönem F1 Yarış Tahmini — Sızıntısız ML/DL & Canlı Streamlit Uygulaması* |
| **2** | `reports/exp3_expanding_cv_2021_2026.png` | **6 Sezon Kayan Doğrulama (2021–2026, 137 Yarış)** + Kayan Conformal Kapsama | *6/6 sezonda Grid Referansını istatistiksel olarak anlamlı (Wilcoxon p = 0.0013) geçen SOTA Ensemble & Conformal Kapsama* |
| **3** | `reports/exp2a_sota_comparison.png` | **2025–2026 SOTA Karşılaştırması** (`RealMLP`, `CatBoost`, `TabICL v2`, `RaceSetTransformer`, `Ensemble`) | *2026 yeni kural döneminde +8.7 puan Podyum P@3 farkı (0.9519 ROC-AUC)* |
| **4** | `reports/exp2b_feature_selection.png` | **Öznitelik Seçimi Tersine Dönüşü (`OriginalSHIO` vs `SHAP`)** | *Veri sızıntısı temizlendiğinde %61 daha az öznitelikle (88→34) yükselen modeller* |
| **5 (Opsiyonel)** | `reports/error_analysis_chart.png` | **47 Yarış Hata Analizi & Yağmurlu Yarış Üstünlüğü** | *Yağmurlu yarışlarda %75.0 vs %66.7 (+8.3 puan) podyum isabeti* |
| **6 (Opsiyonel)** | `reports/shap_summary.png` | **SHAP En Önemli 20 Yarış-Öncesi Öznitelik** | *Grid, pole hız farkı, takım temposu, dinamik Elo ve ıslak zemin formu* |

### Görsel Önizlemeler

![1. LinkedIn Kapak Görseli](linkedin_hero_cover.jpg)

![2. 6 Sezon Kayan Doğrulama ve Conformal Kapsama](exp3_expanding_cv_2021_2026.png)

![3. 2025-2026 SOTA Model Karşılaştırması](exp2a_sota_comparison.png)

![4. Sızıntısız Öznitelik Seçimi Karşılaştırması](exp2b_feature_selection.png)

![5. 2025-2026 Yarış Bazlı Hata Analizi](error_analysis_chart.png)

![6. SHAP Küresel Öznitelik Önemi](shap_summary.png)

---

## 0. Tek Postta Türkçe + İngilizce (Birleşik ~1.650 Karakter — Kopyala-Yapıştır Hazır)

```text
🇹🇷 2024'teki Formula 1 yüksek lisans tezimi sıfırdan denetledim; eski koddaki veri sızıntısını temizleyip projeyi 2014–2026 (13 sezon, 275 GP) için baştan kurdum. 🏎️🔍

• Sıfır Sızıntı & CI: 90 yarış-öncesi öznitelik (Jolpica API, Open-Meteo, dinamik Elo) + otomatik pytest sızıntı testleri.
• 6 Sezon Kayan Doğrulama (137 yarış): SOTA Ensemble (CatBoost + RealMLP + TabICL v2) 6/6 sezonda sıralama kuralını geçti (0.9450 AUC, p=0.0013); 2026'da +8.7 puan Podyum P@3 farkı.
• Galip Modeli & Conformal: 2026'da %73.9 galip isabeti; %95 hedefte %95.7 kapsama; yağmurda %75 vs %66.7.
• Sızıntı temizlenince OriginalSHIO & SHAP öznitelik seçimi modelleri güçlendirdi.

Detaylı karşılaştırma raporu, makale taslağı ve kodlar GitHub'da! 👇

---

🇬🇧 I audited my 2024 Formula 1 M.Sc. thesis, fixed a post-race data leakage bug, and rebuilt the pipeline from scratch across 2014–2026 (13 seasons, 275 GPs). 🏎️🔍

• Zero-Leakage & CI: 90 strictly pre-race features (Jolpica API, Open-Meteo, dynamic Elo) + automated pytest checks.
• 6-Season Expanding CV (137 races): SOTA Ensemble (CatBoost + RealMLP + TabICL v2) beat Grid Baseline in 6/6 seasons (0.9450 AUC, p=0.0013) and +8.7 pts Podium P@3 in 2026.
• Winner Softmax & Conformal: 73.9% winners in 2026; 95.7% coverage at 95% target; 75% vs 66.7% in wet races.
• On clean data, OriginalSHIO & SHAP feature selection improved generalization.

Full analysis, paper drafts & code on GitHub! 👇

🌐 Live App / Canlı Demo: https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/
💻 GitHub: https://github.com/mervebyrk/formula-1

#MachineLearning #DataScience #Formula1 #DeepLearning #CatBoost #Streamlit #YapayZeka
```

---

## 1. Kısa Türkçe LinkedIn Paylaşımı (~1.250 Karakter — Kopyala-Yapıştır Hazır)

```text
2024'te tamamladığım Formula 1 yüksek lisans tezimi bu hafta sıfırdan denetledim ve eski kodumda çok öğretici bir veri sızıntısı (data leakage) yakaladım. 🏎️🔍

Eski çalışmada %99,7 çıkan yapay başarının sebebi, yarış sonrası oluşan puan ve süre farkı sütunlarının eğitim verisinde kalmasıymış.

Projeyi 2014–2026 Hibrit Dönemi (13 sezon, 275 GP, 5.611 pilot-yarış) için baştan inşa edip canlıya aldım:

✅ Sıfır Sızıntı & CI: Yalnızca yarış-öncesi 90 öznitelik (Jolpica API, Open-Meteo hava durumu, dinamik Elo, takım soy ağacı) + otomatik pytest sızıntı testleri.
✅ 6 Sezon Kayan Doğrulama (2021–2026, 137 yarış):
• SOTA Ensemble (CatBoost + RealMLP + TabICL v2): 6/6 sezonda sıralama kuralını geçti (0.9450 AUC, p=0.0013); 2026'da +8.7 puan Podyum P@3 farkı.
• CatBoost Winner Softmax: 4 sezon üst üste Pole'ü geçti (2026'da %73.9 galip isabeti).
• LGBMRanker: En iyi tam grid sıralaması (Spearman 0.6697, p=0.00044).
• Split Conformal Prediction: %95 hedefinde %95.7 kapsama; yağmurlu yarışlarda %75 vs %66.7 podyum isabeti.
✅ Öznitelik Seçimi: Sızıntı temizlenince OriginalSHIO (88→34) ve SHAP modelleri çökertmek yerine güçlendirdi.

🌐 Canlı Demo: https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/
💻 GitHub: https://github.com/mervebyrk/formula-1

#MachineLearning #DataScience #Formula1 #DeepLearning #CatBoost #Streamlit #YapayZeka
```

---

## 2. Short English LinkedIn Post (~1,150 Characters — Ready to Copy-Paste)

```text
I audited my 2024 Formula 1 M.Sc. thesis from scratch — and caught a subtle data leakage bug that flipped the original conclusion. 🏎️🔍

Two post-race columns had slipped into the old feature matrix, inflating accuracy to 99.7%. So I rebuilt the pipeline cleanly across the full 2014–2026 Hybrid Era (13 seasons, 275 GPs, 5,611 starts) and deployed a live app:

✅ Zero-Leakage & CI: 90 strictly pre-race features (Jolpica API, Open-Meteo weather, chronological Elo, unified constructor lineages) + automated perturbation tests.
✅ 6-Season Expanding-Window CV (2021–2026, 137 unseen races):
• SOTA Ensemble (CatBoost + RealMLP + TabICL v2): Beat Grid Baseline in 6/6 seasons (0.9450 ROC-AUC, Wilcoxon p=0.0013) and +8.7 pts Podium P@3 in 2026.
• CatBoost Winner Softmax: Beat Pole Position in 4 straight seasons (73.9% winners in 2026).
• LGBMRanker: Best full-grid ordering across 137 races (Spearman 0.6697, p=0.00044).
• Split Conformal Prediction: 95.7% coverage at 95% target; 75% vs 66.7% in wet races.
✅ Feature Selection Reversal: On clean data, OriginalSHIO (88→34) and SHAP improved generalization.

🌐 Live App: https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/
💻 GitHub: https://github.com/mervebyrk/formula-1

#MachineLearning #DataScience #Formula1 #DeepLearning #CatBoost #Streamlit
```

---

## 3. Detaylı / Uzun Versiyonlar (LinkedIn Article / Medium İçin)

### Türkçe Uzun Versiyon

2024'te tamamladığım Formula 1 yüksek lisans tezimi bu hafta sıfırdan açıp modern mühendislik gözüyle denetledim — ve kendi eski kodumda çok öğretici bir **veri sızıntısı (data leakage)** yakaladım. 🏎️🔍

Eski çalışmamda Karar Ağacı ve Random Forest'ın %99,7 doğruluk almasının, öznitelik seçimi (`OriginalSHIO`) sonrası ise başarının sert düşmesinin gerçek sebebi meğer yarış *bittikten sonra* oluşan iki sütunun (`points` ve `filled_splits`) eğitim matrisinde kalmasıymış.

Bunu fark edince projeyi baştan sona, **2014–2026 Hibrit Motor döneminin tamamını (13 sezon, 275 Grand Prix, 5.611 pilot-yarış)** kapsayacak şekilde yeniden inşa ettim ve canlı web uygulaması olarak yayına aldım:

✅ **Sıfır Veri Sızıntısı & Otomatik CI:** Yalnızca yarış başlamadan önce bilinen **90 öznitelik** (Jolpica F1 API + Open-Meteo geçmiş/tahmin hava durumu, pole & takım arkadaşı hız farkları, dinamik pilot/takım **Elo** reytingleri, birleşik takım soy ağacı ve yarış-içi göreceli sıralamalar) + GitHub Actions CI üzerinde otomatik çalışan **gelecek-bozma sızıntı testleri** (`pytest`).

✅ **6 Sezonluk Kayan Doğrulama (2021–2026, 137 Görülmemiş Yarış + Wilcoxon Testleri):**
- **SOTA Multi-Family Ensemble** (`CatBoost + RealMLP + TabICL v2`): **6/6 sezonda** sıralama turu kuralını geçti (**0.9450 ± 0.0082 ROC-AUC**, Wilcoxon **$p = 0.0013$**); 2025–2026 testinde **0.9519 ROC-AUC**, **0.0603 Brier** ve yeni kuralların başladığı **2026'da %68.1 Podyum P@3 (+8.7 puan!)**
- **RealMLP (`pytabkit`):** Tekli model rekoru — **%71.6 Podyum P@3**
- **LGBMRanker:** 137 yarışta tam grid sıralamasında istatistiksel olarak yüksek anlamlılık (**Spearman 0.6697 vs. 0.6322**, **$p = 0.00044$**)
- **Özel Yarış Galibi Modeli (`CatBoost_Winner_Softmax`):** 2023–2026 arası **4 sezon üst üste** Pole Pozisyonunu geçti (6 sezon ortalama **%60.5** vs. `%56.1`; 2023'te **%86.4**, 2026'da **%73.9**!)
- **Gerçek Sekansiyel Derin Öğrenme (`TemporalAttnLSTM` & `TemporalGRU`) + Özgün `RaceSetTransformer (Plackett-Luce)`:** Pilotun son 8 yarışını okuyan PyTorch modelleriyle **0.9469 AUC** ve 2025'te **%76.4 Podyum P@3**
- **Split Conformal Prediction (%95 hedef):** 6 sezon ortalamasında **%95.73** ampirik kapsama (yarış başına ~4.3 aday pilotla gerçek podyumların **%82.6'sını** yakalıyor) + yağmurlu yarışlarda **%75.0 vs. %66.7 (+8.3 puan)** üstünlük!

✅ **Eski Tezin Sorusu Tersine Döndü:** Sızıntı temizlendiğinde **`OriginalSHIO`** (88 → 34 öznitelik, %61 sıkıştırma) ve **`SHAP`** öznitelik seçimi modelleri bozmak yerine yükseltti (CatBoost `0.9455 → 0.9486` AUC, Karar Ağacı `+7.8` puan P@3, Naive Bayes `+3.3` puan AUC).

Canlı uygulamayı kurulum yapmadan doğrudan tarayıcınızdan deneyebilirsiniz (2025–2026 yarış inceleyici + **Canlı GP & Yağmur "What-If" Simülatörü** dahil):

🌐 **Canlı Demo (Streamlit):** https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/
💻 **GitHub (Kodlar, Testler & Makale Taslakları):** https://github.com/mervebyrk/formula-1

*(Görsellerde 6 sezon kayan doğrulama, 2025–2026 SOTA karşılaştırması ve sızıntısız öznitelik seçimi sonuçlarını inceleyebilirsiniz.)*

Kendi eski projelerimizi eleştirel gözle yeniden kurmak, bazen sıfırdan yeni bir proje yapmaktan çok daha öğretici oluyor. Geri bildirimlerinize her zaman açığım!

#MachineLearning #DataScience #Formula1 #DeepLearning #PyTorch #CatBoost #TabICL #ConformalPrediction #Streamlit #MLOps #YapayZeka

---

## 2. English LinkedIn Post (Ready to Copy-Paste)

I audited my 2024 M.Sc. thesis on Formula 1 race prediction from scratch — and caught a subtle **data leakage** bug that completely overturned the original conclusion. 🏎️🔍

In the original notebooks, two post-race variables (`points` and `filled_splits`) had slipped into the feature matrix, inflating Decision Tree / Random Forest accuracy to ~99.7% and making metaheuristic feature selection (`OriginalSHIO`) look harmful once it removed them.

So I rebuilt the entire system from the ground up across the **full 2014–2026 Hybrid Era (13 seasons, 275 Grands Prix, 5,611 driver starts)** — and deployed an interactive web app:

🔧 **Zero-Leakage Engineering & CI:**
- Replaced the retired Ergast API + Selenium scraping with **Jolpica F1 API** + **Open-Meteo Historical/Forecast Weather API**.
- Engineered **90 strictly pre-race features** (pole/teammate pace deltas, unified constructor lineage across rebrands, chronological multiplayer **Elo**, within-race relative z-scores, Sprint & rain affinity).
- Guarded with automated **future-perturbation zero-leakage tests** running on every commit via GitHub Actions CI.

🏆 **6-Season Expanding-Window CV (2021–2026, 137 Unseen Races + Wilcoxon Tests):**
- **Multi-Family SOTA Ensemble** (`CatBoost + RealMLP + TabICL v2`): Beat the Starting-Grid Baseline in **6/6 seasons** (**0.9450 ± 0.0082 ROC-AUC**, Wilcoxon **$p = 0.0013$**), reaching **0.9519 ROC-AUC**, **0.0603 Brier**, and **68.1% Podium P@3 in 2026 (+8.7 pts)**!
- **RealMLP (`pytabkit`):** Highest single-model Podium P@3 on 2025–2026 at **71.63%**.
- **LGBMRanker:** Highly significant full-grid ordering gain across 137 races (**Spearman 0.6697 vs. 0.6322**, **$p = 0.00044$**).
- **Dedicated Race Winner Model (`CatBoost_Winner_Softmax`):** Beat Pole Position in **4 consecutive seasons (2023–2026)** — **60.5%** 6-season mean (vs. 56.1% Grid) and **73.9% (17/23)** in 2026!
- **True 8-Race Sequential PyTorch GRU / Attention-LSTM & Custom `RaceSetTransformer` (Plackett-Luce):** Up to **0.9469 ROC-AUC** and **76.4% P@3 in 2025**.
- **Feature Selection Reversal:** On clean data, `OriginalSHIO` (88 → 34 features, 61% compression) *improved* CatBoost (`0.9455 → 0.9486` AUC), Decision Tree (`+7.8 pts` P@3), and Naive Bayes (`+3.3 pts` with SHAP Top-15).
- **Rolling Split Conformal Prediction (95% target):** **95.73% 6-season empirical coverage**, shortlisting just **4.28 drivers/race** to capture **82.6%** of actual podium finishers — plus **75.0% vs. 66.7% (+8.3 pts)** in wet races!

Try the live interactive app (including the **2025–2026 Race Explorer** and **Live GP + Rain What-If Simulator**):

🌐 **Live Streamlit App:** https://formula-1-v33aihygqborwfyi7urelj.streamlit.app/
💻 **GitHub Repo (Code, Tests & Manuscript Drafts):** https://github.com/mervebyrk/formula-1

Auditing your own past ML work ruthlessly is one of the best engineering exercises you can do. Feedback welcome!

#MachineLearning #DeepLearning #DataScience #Formula1 #PyTorch #TabICL #RealMLP #CatBoost #ConformalPrediction #Streamlit #SportsAnalytics #OpenSource
