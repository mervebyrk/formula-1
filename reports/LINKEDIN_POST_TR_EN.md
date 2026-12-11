# LinkedIn Paylaşım Taslakları (Türkçe & İngilizce)

> **Kullanım Notu:** Streamlit Community Cloud'a (`app/streamlit_app.py`) bağladıktan sonra `[CANLI_DEMO_LINKI]` alanına kendi `https://...streamlit.app` bağlantınızı yapıştırın. Paylaşıma görsel olarak `reports/exp2a_sota_comparison.png` veya `reports/exp3_expanding_cv_2021_2026.png` grafiğini eklemeniz etkileşimi ciddi biçimde artırır.

---

## 1. Türkçe LinkedIn Paylaşımı (Önerilen — Hikaye + Teknik Derinlik)

2024'te tamamladığım Formula 1 yüksek lisans tezimi bu hafta sıfırdan açıp modern mühendislik gözüyle denetledim — ve kendi eski kodumda çok öğretici bir **veri sızıntısı (data leakage)** yakaladım. 🏎️🔍

Eski çalışmamda Karar Ağacı ve Random Forest'ın %99,7 doğruluk almasının, öznitelik seçimi (`OriginalSHIO`) sonrası ise başarının aniden düşmesinin gerçek sebebi meğer yarış *bittikten sonra* oluşan iki sütunun (`points` ve `filled_splits`) eğitim matrisinde kalmasıymış.

Bunu fark edince projeyi baştan sona, **2014–2026 Hibrit Motor döneminin tamamını (13 sezon, 275 yarış, 5.611 pilot-yarış)** kapsayacak şekilde yeniden inşa ettim:

✅ **Sıfır Veri Sızıntısı Garantisi:** Yalnızca yarış başlamadan önce bilinen **90 öznitelik** (Jolpica F1 API + Open-Meteo geçmiş hava durumu, pole/takım arkadaşı hız farkları, dinamik pilot/takım **Elo** reytingleri, birleşik takım soy ağacı ve yarış-içi rakiplere göre göreceli sıralamalar) + bunu matematiksel olarak kanıtlayan otomatik `pytest` sızıntı testleri (GitHub Actions CI).

✅ **Eski Tezin Sorusu Tersine Döndü:** Sızıntı temizlendiğinde **`OriginalSHIO`** (88 → 34 öznitelik, %61 sadeleştirme) ve **`SHAP`** öznitelik seçimi modelleri çökertmek yerine korudu, hatta yükseltti (CatBoost `0.9455 → 0.9486` AUC, Decision Tree `+7.8` puan P@3, Naive Bayes `+3.3` puan AUC).

✅ **2025–2026 Yeni Nesil (SOTA) Yöntemler (Colab Pro T4 GPU):**
- **SOTA Multi-Family Ensemble** (`CatBoost + RealMLP + YetiRank + RaceSetTransformer + TabICL v2`): Hiç görülmemiş 2025–2026 testinde **0.9519 ROC-AUC**, **0.0603 Brier**, yeni kuralların başladığı **2026 sezonunda %68.1 Podyum P@3** (sıralama turu kuralına göre **+8.7 puan!**)
- **RealMLP (PyTabKit):** Tekli model rekoru — **%71.6 Podyum P@3**
- **Gerçek Sekansiyel Derin Öğrenme (`TemporalAttnLSTM` & `TemporalGRU`):** Pilotun son 8 geçmiş yarışını okuyan PyTorch mimarisiyle **0.9469 AUC** ve 2025'te **%76.4 Podyum P@3**
- **Özel Yarış Galibi Modeli (`CatBoost_Winner_Softmax`):** 2026 sezonunda **17/23 (%73.9)** yarış galibi isabeti (**+8.7 puan** sıralama kuralı üstü!)
- **Split Conformal Prediction:** %95 hedefinde gerçekte **%96.35** kapsama (yarış başına ~4.3 aday pilotla gerçek podyumların **%83'ünü** yakalıyor!)
- **Yağmurlu Yarışlar:** Islak zeminde **%75.0** podyum isabeti (sıralama kuralı `%66.7` → **+8.3 puan**!)

Tüm kodlar, hafif üretim modelleri, CLI ve **canlı yarış tahmin modlu Streamlit paneli** açık kaynak olarak GitHub'da:
🔗 GitHub: https://github.com/mervebyrk/formula-1
🌐 Canlı Demo: `[CANLI_DEMO_LINKI]`

Kendi eski projelerimizi eleştirel gözle yeniden kurmak, bazen sıfırdan yeni proje yapmaktan çok daha fazla şey öğretiyor. Görüş ve geri bildirimlerinize her zaman açığım!

#MachineLearning #DataScience #Formula1 #DeepLearning #PyTorch #CatBoost #TabICL #ConformalPrediction #MLOps #Python #YapayZeka

---

## 2. English LinkedIn Post (International Tech / ML Engineering Audience)

I audited my 2024 M.Sc. thesis on Formula 1 race prediction from scratch — and caught a subtle **data leakage** bug that completely changed the scientific conclusion. 🏎️📊

In the original notebooks, two post-race columns (`points` and `filled_splits`) had slipped into the feature matrix, creating an artificial ~99.7% accuracy for Decision Trees/Random Forests and making metaheuristic feature selection (`OriginalSHIO`) look harmful once it removed them.

So I rebuilt the entire pipeline from the ground up for the **full 2014–2026 Hybrid Era (13 seasons, 275 Grands Prix, 5,611 driver starts)** using **2025–2026 SOTA ML & Deep Learning**:

🔧 **Engineering & Leakage-Free Contract:**
- Migrated from the retired Ergast API + Selenium scraping to **Jolpica F1 API** + **Open-Meteo Historical/Forecast Weather API**.
- Engineered **90 strictly pre-race features** (pole & teammate qualifying pace deltas, unified constructor lineage across rebrands, chronological multiplayer **Elo**, within-race relative z-scores, Sprint & rain affinity).
- Protected with automated **future-perturbation zero-leakage unit tests** in GitHub Actions CI.

🏆 **Key Results on Strictly Unseen 2025–2026 Races (47 GPs, incl. 2026 New Reg Era):**
- **Multi-Family SOTA Ensemble** (`CatBoost + RealMLP + CatBoostRanker + PyTorch Race Set-Transformer [Plackett-Luce] + TabICL v2`): **0.9519 ROC-AUC**, **0.0603 Brier**, **68.1% Podium P@3 in 2026** (**+8.7 pts** above Grid Baseline!).
- **RealMLP (`pytabkit`):** Highest single-model Podium Precision@3 at **71.63%**.
- **True 8-Race Sequential PyTorch GRU / Attention-LSTM:** **0.9469 ROC-AUC** and **76.4% P@3 in 2025**.
- **Dedicated Race Winner Model (`CatBoost_Winner_Softmax`):** **0.9771 ROC-AUC** and **17/23 (73.9%)** winners correctly called in 2026 (**+8.7 pts** over Pole Position!).
- **Feature Selection Reversal:** Once leakage was removed, `OriginalSHIO` (88 → 34 features, 61% compression) *improved* CatBoost (`0.9455 → 0.9486` AUC), Decision Tree (`+7.8 pts` P@3), and Naive Bayes (`+3.3 pts` with SHAP Top-15).
- **Split Conformal Prediction:** Calibrated on 2024 → achieved **96.35% empirical coverage** on 2025–2026 at a 95% target, shortlisting just **4.26 drivers/race** to capture **83.0%** of actual podiums.

Everything — reproducible data pipeline, saved `.cbm` models, live upcoming GP predictor, and an interactive **Streamlit** dashboard — is open source:
🔗 GitHub: https://github.com/mervebyrk/formula-1
🌐 Live App: `[CANLI_DEMO_LINKI]`

Auditing your own past ML work ruthlessly is one of the best engineering exercises you can do. Feedback welcome!

#MachineLearning #DeepLearning #DataScience #Formula1 #PyTorch #TabICL #RealMLP #CatBoost #ConformalPrediction #SportsAnalytics #OpenSource
